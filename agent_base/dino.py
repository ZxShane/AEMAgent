import cv2
import torch
import numpy as np
import os
import requests
import base64
import re
from collections import deque
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# 兼容 MoviePy 1.x 和 2.x 的导入
try:
    from moviepy import VideoFileClip, concatenate_videoclips
except ImportError:
    from moviepy.editor import VideoFileClip, concatenate_videoclips

import logging
# 关闭 MoviePy 烦人的输出日志
logging.getLogger("moviepy").setLevel(logging.ERROR)

class MoviePyStreamingDetector:
    def __init__(self, model_path=os.environ.get("AEM_DINO_MODEL_PATH", "models/dinov3"), device="cuda",
                 threshold=0.04, alpha=0.1, peak_ratio=2.5, history_size=12,
                 max_llm_frames=16, save_dir="saved_events"):
        """
        基于 MoviePy 磁盘裁剪的流式惊奇检测器。
        完美解决 OOM 问题，原生保留音频，支持无缝跨文件拼接，并将事件切片永久保存。
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        print("Loading DINOv3 for System 1...")

        self.processor = AutoImageProcessor.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # 算法参数
        self.threshold = threshold
        self.alpha = alpha
        self.peak_ratio = peak_ratio
        self.max_llm_frames = max_llm_frames

        # [新增] 本地持久化保存目录与事件计数器
        self.save_dir = save_dir
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        self.event_counter = 0  # 用于生成 eventid
        self.min_event_duration = 3.0
        self.rejection_cooldown = max(1.0, self.min_event_duration * 0.5)
        self.rejected_peak_until = 0.0
        self.last_event_path = None
        # ==========================================
        # 核心：时间轴映射与元数据追踪 (替代内存 Frame Buffer)
        # ==========================================
        self.ema_background = None
        self.surprise_history = deque(maxlen=history_size)

        # 记录视频块元数据: [(video_path, global_start_time, duration), ...]
        self.chunk_history = []
        self.global_time_offset = 0.0 # 当前系统的全局绝对时间
        self.last_event_time = 0.0    # 上次事件触发的全局时间

        # [新增] 记录视频流的起始绝对时间（从文件名提取）
        self.base_timestamp_seconds = None
        # [新增] 记录从文件名提取的当前天数和主角名，用于文件命名
        self.current_day = "DAYX"
        self.current_ego = "Unknown"

    @staticmethod
    def parse_hhmmssff(time_str):
        """将 11094208 格式解析为绝对秒数"""
        h = int(time_str[0:2])
        m = int(time_str[2:4])
        s = int(time_str[4:6])
        f = int(time_str[6:8])
        return h * 3600 + m * 60 + s + f / 100.0

    @staticmethod
    def format_hhmmssff(seconds):
        """将绝对秒数格式化回 11094208 格式"""
        total_cs = int(round(seconds * 100))
        f = total_cs % 100
        total_s = total_cs // 100
        s = total_s % 60
        total_m = total_s // 60
        m = total_m % 60
        h = total_m // 60
        return f"{h:02d}{m:02d}{s:02d}{f:02d}"

    def _extract_event_with_moviepy(self, start_g, end_g, event_id):
        """
        当事件触发时，利用 MoviePy 从原始磁盘文件中精准裁切并拼接事件段。
        """
        if start_g >= end_g: return None

        clips_to_concat = []

        # 1. 遍历历史文件，找出与 [start_g, end_g] 有交集的文件
        for path, c_start_g, c_dur in self.chunk_history:
            c_end_g = c_start_g + c_dur

            # 如果该文件在事件范围之外，跳过
            if c_end_g <= start_g or c_start_g >= end_g:
                continue

            # 计算在该文件内部的本地截取时间
            local_start = max(0.0, start_g - c_start_g)
            local_end = min(c_dur, end_g - c_start_g)

            # 使用 MoviePy 提取子片段 (自带音频)
            try:
                clip = VideoFileClip(path)
                # 兼容新版 MoviePy 2.x 的 subclipped
                if hasattr(clip, 'subclipped'):
                    clip = clip.subclipped(local_start, local_end)
                else:
                    clip = clip.subclip(local_start, local_end)
                clips_to_concat.append(clip)
            except Exception as e:
                print(f"  [Warning] MoviePy failed to load chunk {path}: {e}")

        if not clips_to_concat:
            return None

        # 2. 拼接可能跨文件的子片段
        if len(clips_to_concat) > 1:
            final_clip = concatenate_videoclips(clips_to_concat)
        else:
            final_clip = clips_to_concat[0]

        # 3. 导出时尽量保留原始帧率，避免事件视频过于卡顿
        #    这里不再按事件时长压到极低 fps，而是限制在一个更平滑的范围内。
        source_fps = None
        for clip in clips_to_concat:
            clip_fps = getattr(clip, 'fps', None)
            if clip_fps:
                source_fps = float(clip_fps)
                break
        if source_fps is None:
            source_fps = float(getattr(final_clip, 'fps', None) or 24.0)

        target_fps = max(12.0, min(24.0, source_fps))

        if hasattr(final_clip, 'with_fps'):
            final_clip = final_clip.with_fps(target_fps)
        else:
            final_clip = final_clip.set_fps(target_fps)

        # 4. 导出为永久 MP4 文件并转 Base64
        # 转换相对时间为基于文件名的绝对时间 11094208 格式
        start_abs = self.base_timestamp_seconds + start_g
        end_abs = self.base_timestamp_seconds + end_g

        start_str = self.format_hhmmssff(start_abs)
        end_str = self.format_hhmmssff(end_abs)

        # [修改]：更改命名规则为 DAY*-Egoname-eventID-starttime-endtime.mp4
        filename = f"{self.current_day}-{self.current_ego}-event{event_id}-{start_str}-{end_str}.mp4"
        out_path = os.path.join(self.save_dir, filename)
        self.last_event_path = out_path

        video_b64 = None
        try:
            # 强制使用高兼容性编码
            final_clip.write_videofile(
                out_path,
                codec="libx264",
                audio_codec="aac",
                logger=None
            )

            # 读取转为 Base64
            with open(out_path, "rb") as f:
                video_b64 = base64.b64encode(f.read()).decode('utf-8')

        except Exception as e:
            print(f"  [Error] Failed to encode or read video {out_path}: {e}")

        finally:
            # 必须用 finally 清理内存对象，防止内存泄漏
            try:
                final_clip.close()
                for c in clips_to_concat:
                    c.close()
            except:
                pass

            print(f"     [Saved] 事件视频已永久保留至: {out_path}")

        return video_b64

    @torch.no_grad()
    def process_video_chunk(self, video_path, sample_rate=2, on_event_callback=None):
        """
        流式灌入视频块
        """
        # [新增] 从文件名中提取 DAY 和 Egoname
        # Example: DAY1_SUBJECT_01_11094208.mp4 -> parts = [DAY1, SUBJECT, 01, 11094208]
        base_name = os.path.basename(video_path).split('.')[0]
        parts = base_name.split('_')
        if len(parts) >= 4:
            self.current_day = parts[0] if parts[0].startswith('DAY') else "DAYX"
            self.current_ego = parts[-2] # 倒数第二个通常是名字

        # 第一次处理视频时，尝试从文件名中提取绝对基础时间
        if self.base_timestamp_seconds is None:
            match = re.search(r'(\d{8})(?:\.\w+)?$', video_path)
            if match:
                time_str = match.group(1)
                self.base_timestamp_seconds = self.parse_hhmmssff(time_str)
                print(f"  [Info] 已从文件名提取基础时间戳: {time_str} (秒数: {self.base_timestamp_seconds:.2f})")
            else:
                self.base_timestamp_seconds = 0.0
                print(f"  [Info] 未能从文件名匹配到时间戳格式，默认使用相对时间 0.00。")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error opening {video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        # 登记当前 chunk 的元数据
        self.chunk_history.append((video_path, self.global_time_offset, duration))
        print(f"Streaming chunk: {video_path} | Global Time: {self.global_time_offset:.2f}s -> {(self.global_time_offset+duration):.2f}s")

        local_frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            current_timestamp = self.global_time_offset + (local_frame_idx / fps)

            # 每隔 sample_rate 帧，进行一次惊奇值计算
            if local_frame_idx % sample_rate == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                inputs = self.processor(images=Image.fromarray(frame_rgb), return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                current_feat = torch.nn.functional.normalize(outputs.pooler_output, p=2, dim=1)

                surprise = 0.0
                if self.ema_background is not None:
                    similarity = torch.mm(current_feat, self.ema_background.t()).item()
                    surprise = 1.0 - similarity
                    self.ema_background = self.alpha * current_feat + (1 - self.alpha) * self.ema_background
                    self.ema_background = torch.nn.functional.normalize(self.ema_background, p=2, dim=1)
                else:
                    self.ema_background = current_feat

                is_peak = False
                if current_timestamp > 1.0 and current_timestamp > self.rejected_peak_until and len(self.surprise_history) > 0:
                    avg_surprise = np.mean(self.surprise_history)
                    if surprise > self.threshold and surprise > (avg_surprise * self.peak_ratio):
                        if (current_timestamp - self.last_event_time) > self.min_event_duration:
                            is_peak = True
                self.surprise_history.append(surprise)

                # ==========================================
                # 触发事件：使用 MoviePy 从磁盘切分
                # ==========================================
                if is_peak:
                    print(f"  -> Surprise Peak at {current_timestamp:.2f}s! Extracting event video...")

                    tentative_event_id = self.event_counter + 1
                    base64_video = self._extract_event_with_moviepy(self.last_event_time, current_timestamp, tentative_event_id)

                    accepted = bool(base64_video)
                    if accepted and on_event_callback:
                        callback_result = on_event_callback(base64_video, current_timestamp)
                        if callback_result is not None:
                            accepted = bool(callback_result)

                    if accepted:
                        self.event_counter = tentative_event_id
                        self.last_event_time = current_timestamp

                        # 维护元数据列表，剔除已经被完全处理完的历史 chunk，防止内存溢出
                        self.chunk_history = [
                            c for c in self.chunk_history
                            if (c[1] + c[2]) > self.last_event_time
                        ]
                    else:
                        self.rejected_peak_until = current_timestamp + self.rejection_cooldown
                        if self.last_event_path and os.path.exists(self.last_event_path):
                            try:
                                os.remove(self.last_event_path)
                            except Exception:
                                pass
                        self.last_event_path = None

            local_frame_idx += 1

        self.global_time_offset += duration
        cap.release()

    def flush_remaining(self, on_event_callback=None):
        """处理视频流结束时遗留的最后一段片段"""
        if self.global_time_offset > self.last_event_time:
            print(f"Flushing end-of-day buffer (-> {self.global_time_offset:.2f}s)...")
            self.event_counter += 1
            base64_video = self._extract_event_with_moviepy(self.last_event_time, self.global_time_offset, self.event_counter)
            if on_event_callback and base64_video:
                on_event_callback(base64_video, self.global_time_offset)

# ==========================================
# 模拟系统调度入口 (示例用法)
# ==========================================
def system2_processing(event_data, end_timestamp):
    # 此处打印 Base64 字符串的前 50 个字符作为确认
    str_preview = event_data[:50] + "..." if isinstance(event_data, str) else str(type(event_data))
    print(f"     [System 2] Received Base64 data payload ({str_preview}) for event ending at {end_timestamp:.2f}s")
