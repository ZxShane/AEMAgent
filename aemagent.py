import logging
import concurrent.futures
import os
import json
import glob
import cv2
import random
import re
import base64
import tempfile
from moviepy import *

# 屏蔽 moviepy 烦人的输出日志
logging.getLogger("moviepy").setLevel(logging.ERROR)

# 从我们刚刚封装好的 agent_base 模块中导入三大核心组件
from agent_base import MoviePyStreamingDetector, QwenOmniVideoReflector, SemanticGraphAgent


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_VIDEO_DIR = os.environ.get("AEM_DATASET_ROOT", os.path.join(CURRENT_DIR, "data", "videos"))
BASE_OUTPUT_DIR = os.environ.get("AEM_OUTPUT_ROOT", os.path.join(CURRENT_DIR, "output"))
BASE_TRANSCRIPT_DIR = os.environ.get("AEM_TRANSCRIPT_ROOT", os.path.join(CURRENT_DIR, "data", "transcripts"))

api_pool = {
    "qwen3-vl": os.environ.get("AEM_LLM_API_URL", "http://127.0.0.1:8004/v1/chat/completions"),
    "qwen3-omni": os.environ.get("AEM_OMNI_API_URL", "http://127.0.0.1:8010/v1/chat/completions")
}
omni_api = api_pool["qwen3-omni"]
llm_api = api_pool["qwen3-vl"]

class AEMAgent:
    def __init__(self, dino_detector, omni_extractor, llm_memory, event_log_path="event_timestamps.json", frames_dir="event_frames", ego_name="Unknown", current_day="Unknown", transcript_root=None):
        """
        初始化 AEMAgent 认知智能体。
        """
        self.dino = dino_detector
        self.omni = omni_extractor
        self.llm = llm_memory

        # 智能体的短时状态追踪
        self.current_time = 0.0
        self.event_counter = 0
        self.ego_name = ego_name
        self.current_day = current_day
        self.stream_base_time = 0.0

        # 本地记录时间戳的文件路径
        self.event_log_path = event_log_path

        # 记录随机采样图像的保存文件夹路径
        self.frames_dir = frames_dir
        os.makedirs(self.frames_dir, exist_ok=True)

        # 初始化时创建一个空的 JSON 数组
        with open(self.event_log_path, 'w', encoding='utf-8') as f:
            json.dump([], f)

        logging.basicConfig(level=logging.INFO, format='%(asctime)s - [AEM Agent] %(message)s')
        self.logger = logging.getLogger(__name__)

        # System 2 异步认知线程池 (单队列)
        self.system2_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        self.transcript_root = self._normalize_transcript_root(transcript_root)
        if not self.transcript_root and BASE_TRANSCRIPT_DIR and os.path.isdir(BASE_TRANSCRIPT_DIR):
            self.transcript_root = BASE_TRANSCRIPT_DIR

    @staticmethod
    def _infer_transcript_root(video_path):
        if not video_path:
            return None
        path_parts = os.path.normpath(video_path).split(os.sep)
        for idx, part in enumerate(path_parts):
            if part == "EgoLife" and idx + 1 < len(path_parts):
                parent = os.path.join(*path_parts[:idx])
                candidate = os.path.join(parent, "EgoLifeCap", "Transcript")
                if os.path.isdir(candidate):
                    return candidate
        return None

    @staticmethod
    def _normalize_transcript_root(path_hint):
        if not path_hint:
            return None
        normalized = os.path.expanduser(path_hint)
        return normalized if os.path.isdir(normalized) else None

    @staticmethod
    def _parse_srt_timestamp(ts):
        hh, mm, ss_ms = ts.split(":")
        ss, ms = ss_ms.replace(",", ".").split(".")
        return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0

    def _find_transcript_path(self, video_path):
        if not self.transcript_root:
            self.transcript_root = self._infer_transcript_root(video_path)

        if not self.transcript_root:
            return None

        base_name = os.path.splitext(os.path.basename(video_path))[0]
        base_parts = base_name.split("_")
        ego_folder = base_parts[0] if base_parts else None
        if len(base_parts) >= 2:
            ego_folder = "_".join(base_parts[:2])
        day_name = None

        path_parts = os.path.normpath(video_path).split(os.sep)
        for item in reversed(path_parts):
            if item.startswith("DAY"):
                day_name = item
                break

        candidate = os.path.join(self.transcript_root, ego_folder or "", day_name or "", f"{base_name}.srt")
        if os.path.exists(candidate):
            return candidate

        if day_name:
            fallback = os.path.join(self.transcript_root, ego_folder or "", f"{base_name}.srt")
            if os.path.exists(fallback):
                return fallback

        matches = glob.glob(os.path.join(self.transcript_root, "**", f"{base_name}.srt"), recursive=True)
        return matches[0] if matches else None

    def _extract_transcript_between(self, video_path, abs_start_sec, abs_end_sec):
        transcript_path = self._find_transcript_path(video_path)
        if not transcript_path or not os.path.exists(transcript_path):
            self.logger.info("[Transcript] Transcript file not found for current chunk, fallback to no transcript context.")
            return ""

        pattern = re.compile(r"(\d{2}:\d{2}:\d{2}[\.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[\.,]\d{3})")
        chunks = []

        try:
            with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.read().splitlines()

            idx = 0
            while idx < len(lines):
                line = lines[idx].strip()
                match = pattern.match(line)
                if not match:
                    idx += 1
                    continue

                s_start = self._parse_srt_timestamp(match.group(1))
                s_end = self._parse_srt_timestamp(match.group(2))
                overlap = not (s_end < abs_start_sec or s_start > abs_end_sec)

                idx += 1
                chunk_lines = []
                while idx < len(lines) and lines[idx].strip():
                    text = lines[idx].strip()
                    if not text.isdigit():
                        chunk_lines.append(text)
                    idx += 1

                if overlap and chunk_lines:
                    chunks.append(" / ".join(chunk_lines))

                while idx < len(lines) and not lines[idx].strip():
                    idx += 1

        except Exception as exc:
            self.logger.warning(f"Failed to parse transcript file {transcript_path}: {exc}")
            return ""

        return "\n".join(chunks)

    def _parse_time_from_filename(self, filename):
        """解析视频文件名中的绝对时间"""
        try:
            base = os.path.basename(filename).split('.')[0]
            time_str = base.split('_')[-1]
            if len(time_str) >= 8 and time_str.isdigit():
                h = int(time_str[0:2])
                m = int(time_str[2:4])
                s = int(time_str[4:6])
                ms = int(time_str[6:8])
                return h * 3600 + m * 60 + s + ms / 100.0
        except Exception as e:
            self.logger.warning(f"Failed to parse time from filename {filename}: {e}")
        return 0.0

    def _format_absolute_time(self, abs_seconds):
        """格式化为 HH:MM:SS.xx"""
        h = int(abs_seconds // 3600)
        m = int((abs_seconds % 3600) // 60)
        s = int(abs_seconds % 60)
        ms = int(round((abs_seconds - int(abs_seconds)) * 100))
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:02d}"

    def _save_random_frame(self, video_b64, output_path):
        """将 Base64 视频解码并随机抽取一帧保存到本地 (在后台线程执行)"""
        if not video_b64:
            return
        temp_path = None
        try:
            video_bytes = base64.b64decode(video_b64)
            fd, temp_path = tempfile.mkstemp(suffix='.mp4')
            os.close(fd)
            with open(temp_path, 'wb') as f:
                f.write(video_bytes)

            cap = cv2.VideoCapture(temp_path)
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames > 0:
                    random_frame_idx = random.randint(0, total_frames - 1)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, random_frame_idx)
                    ret, frame = cap.read()
                    if ret:
                        cv2.imwrite(output_path, frame)
                        self.logger.info(f"📸 Random frame saved to {output_path}")
                cap.release()
        except Exception as e:
            self.logger.warning(f"Failed to extract random frame: {e}")
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

    def _extract_audio_from_b64(self, video_b64):
        """从含有音频的 MP4 Base64 流中剥离并返回纯音频的 Base64 (WAV格式)"""
        if not video_b64:
            return None
        try:
            video_bytes = base64.b64decode(video_b64)
            fd_vid, temp_video_path = tempfile.mkstemp(suffix='.mp4')
            os.close(fd_vid)
            with open(temp_video_path, 'wb') as f:
                f.write(video_bytes)

            clip = VideoFileClip(temp_video_path)
            if clip.audio is None:
                clip.close()
                os.remove(temp_video_path)
                return None

            fd_aud, temp_audio_path = tempfile.mkstemp(suffix='.wav')
            os.close(fd_aud)
            clip.audio.write_audiofile(temp_audio_path, logger=None)

            with open(temp_audio_path, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode('utf-8')

            clip.close()
            os.remove(temp_video_path)
            os.remove(temp_audio_path)
            return audio_b64
        except Exception as e:
            self.logger.warning(f"Audio extraction failed: {e}")
            return None

    def process_video_stream(self, video_chunks, ego_name=None, current_day=None):
        """模拟视频流输入"""
        if ego_name:
            self.ego_name = ego_name
        if current_day:
            self.current_day = current_day

        if video_chunks:
            self.stream_base_time = self._parse_time_from_filename(video_chunks[0])

        self.logger.info(f"Agent started processing stream for Ego: {self.ego_name} on {self.current_day}. Base time set to {self._format_absolute_time(self.stream_base_time)}")

        for chunk in video_chunks:
            self.logger.info(f"Ingesting new video chunk: {chunk}")
            self.current_chunk = chunk

            self.dino.process_video_chunk(
                video_path=chunk,
                sample_rate=2,
                on_event_callback=self._on_surprise_event_triggered
            )

        self._flush()

    def _on_surprise_event_triggered(self, event_video_b64, timestamp, surprise=None):
        """【事件分发器】：事件触发，快速保存 JSON，推入后台队列"""
        duration = timestamp - self.current_time
        relative_start = self.current_time
        relative_end = timestamp

        abs_start_sec = self.stream_base_time + relative_start
        abs_end_sec = self.stream_base_time + relative_end

        abs_start_str = self._format_absolute_time(abs_start_sec)
        abs_end_str = self._format_absolute_time(abs_end_sec)

        event_time_label = f"{abs_start_str} to {abs_end_str}"
        self.logger.info(f"🚨 Surprise Peak! Absolute Time Range: {event_time_label} | Dispatching to System 2...")

        self.current_time = timestamp
        self.event_counter += 1

        # 生成随机帧的保存名称及路径
        image_filename = f"{self.current_day}-{self.ego_name}-event{self.event_counter}-{abs_start_str}-{abs_end_str}.jpg"
        image_filepath = os.path.join(self.frames_dir, image_filename)

        event_record = {
            "event_id": self.event_counter,
            "ego_name": self.ego_name,
            "day": self.current_day,
            "time": round(duration, 2),
            "image_name": image_filename,
            "surprise":surprise,
            "time_stamp": [
                {
                    "video_name": os.path.basename(getattr(self, 'current_chunk', 'unknown_video')),
                    "timestamp": event_time_label,
                    "start_time_abs": abs_start_str,
                    "end_time_abs": abs_end_str
                }
            ]
        }

        try:
            with open(self.event_log_path, 'r', encoding='utf-8') as f:
                events_data = json.load(f)
        except Exception:
            events_data = []

        events_data.append(event_record)

        with open(self.event_log_path, 'w', encoding='utf-8') as f:
            json.dump(events_data, f, ensure_ascii=False, indent=4)

        self.system2_executor.submit(
            self._run_system2_pipeline,
            event_video_b64,
            event_time_label,
            image_filepath,
            self.current_day,
            abs_start_sec,
            abs_end_sec,
            getattr(self, 'current_chunk', '')
        )

    def _run_system2_pipeline(self, event_video_b64, event_time_label, image_filepath, current_day, abs_start_sec, abs_end_sec, video_chunk_path):
        """【后台工作线程】：执行慢速认知反思的地方 (System 2)"""
        try:
            # 第一步：保存随机图像
            self._save_random_frame(event_video_b64, image_filepath)

            # 第二步：在 Agent 侧显式提取纯音频流
            self.logger.info(f"[System 2 Thread] Extracting audio stream from event video...")
            event_audio_b64 = self._extract_audio_from_b64(event_video_b64)

            transcript_context = self._extract_transcript_between(video_chunk_path, abs_start_sec, abs_end_sec)
            if transcript_context:
                self.logger.info(f"[System 2 Thread] Loaded transcript context for [{event_time_label}].")

            # 第三步：只用台词线索构建人物关系输入，不做人脸/人物检测
            detected_persons_info = [{
                "name": self.ego_name,
                "image_rgb": None,
                "relations": transcript_context or "",
                "crop_b64": None,
                "image_path": image_filepath,
            }]

            # 第四步：多模态感知 (明确传入视频和音频双参数), 并把 transcript 上下文注入到 caption 提示词
            self.logger.info(f"[System 2 Thread] Omni is analyzing the event at [{event_time_label}]...")
            try:
                memory_node = self.omni.reflect_on_clip(
                    video_b64=event_video_b64,
                    audio_b64=event_audio_b64,
                    timestamp=event_time_label,
                    image_filepath=image_filepath,
                    detected_persons=detected_persons_info,
                    current_day=current_day,
                    transcript_context=transcript_context
                )
            except TypeError:
                # 向后兼容旧版 QwenOmniVideoReflector，不支持 transcript_context 参数的场景
                memory_node = self.omni.reflect_on_clip(
                    video_b64=event_video_b64,
                    audio_b64=event_audio_b64,
                    timestamp=event_time_label,
                    image_filepath=image_filepath,
                    detected_persons=detected_persons_info,
                    current_day=current_day,
                )

            if not memory_node:
                self.logger.warning(f"[System 2 Thread] Omni failed to extract information at [{event_time_label}].")
                return

            fact_text = str(memory_node.get("fact", memory_node.get("fact_caption", "")))
            current_prediction_text = str(
                memory_node.get("prediciton")
                or memory_node.get("prediction")
                or memory_node.get("predict")
                or ""
            )

            # 第六步：知识图谱更新
            self.logger.info(f"[System 2 Thread] Executing Graph Update for [{event_time_label}]...")

            self.llm.process_surprise_event(
                current_fact_text=fact_text,
                current_prediction_text=current_prediction_text,
                detected_persons_info=detected_persons_info,
                timestamp=event_time_label,
                current_day=current_day
            )

            self.logger.info(f"✅ [System 2 Thread] Event [{event_time_label}] consolidated into memory graph.\n")

        except Exception as e:
            self.logger.error(f"❌ [System 2 Thread] 严重崩溃，错误详情: {e}", exc_info=True)

    def _flush(self):
        """清理缓冲区，等待后台线程跑完"""
        self.logger.info("Flushing remaining buffer at end of day...")
        self.dino.flush_remaining(on_event_callback=self._on_surprise_event_triggered)

        self.logger.info("Video stream ended. Waiting for background cognitive tasks to finish...")
        self.system2_executor.shutdown(wait=True)
        self.logger.info("All cognitive processing complete. Agent goes to sleep.")


# ==========================================
# 运行示例：批量处理 EgoLife 数据集的多主角、多天视频
# ==========================================
