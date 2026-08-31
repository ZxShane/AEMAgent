import os
import json
import base64
import requests
import tempfile
import logging
import re
import uuid
from moviepy import *

# 屏蔽 moviepy 烦人的输出日志
logging.getLogger("moviepy").setLevel(logging.ERROR)

_PROMPT_DIR_CANDIDATES = [
    os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "prompts")),
]


def _load_prompt_template(filename, fallback_text):
    for prompt_dir in _PROMPT_DIR_CANDIDATES:
        prompt_path = os.path.join(prompt_dir, filename)
        if os.path.exists(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
    return fallback_text


class QwenOmniVideoReflector:
    def __init__(self, api_url=os.environ.get("AEM_OMNI_API_URL", "http://127.0.0.1:8010/v1/chat/completions"),
                 model_name=os.environ.get("AEM_OMNI_MODEL", "Qwen3-Omni-30B-A3B"),
                 output_log="omni_memory_log.jsonl",
                 egoname="Unknown",
                 use_audio_in_video: bool = True,
                 unique_media_uuid: bool = False):
        """
        初始化视频反思模块 (API 调用版 - 支持音视频分离发送)
        :param api_url: Qwen3-Omni 部署的 API 接口地址
        :param model_name: 模型注册的名称或网关 Endpoint ID
        :param api_url: OpenAI-compatible chat-completions endpoint
        :param output_log: 保存输出的文件路径 (默认 jsonl 格式)
        """
        self.api_url = api_url
        self.model_name = model_name
        self.output_log = output_log
        self.eposide_memory = []
        self.egoname = egoname
        self.use_audio_in_video = use_audio_in_video
        self.unique_media_uuid = unique_media_uuid

    def _media_uuid(self, modality):
        if not self.unique_media_uuid:
            return None
        return f"{modality}-{uuid.uuid4().hex}"

    def _add_media_uuid(self, part, modality):
        media_uuid = self._media_uuid(modality)
        if media_uuid is not None:
            part["uuid"] = media_uuid
        return part

    def _encode_file_base64(self, file_path):
        """将物理文件转换为 Base64 编码"""
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def _extract_audio_base64(self, video_path):
        """从视频中提取音频，并返回音频的 Base64 编码"""
        try:
            clip = VideoFileClip(video_path)
            if clip.audio is None:
                return None

            # 创建临时音频文件 (WAV格式兼容性最好)
            fd, temp_audio_path = tempfile.mkstemp(suffix='.wav')
            os.close(fd)

            # 提取并写入本地临时文件
            clip.audio.write_audiofile(temp_audio_path, logger=None)

            # 转 Base64
            audio_b64 = self._encode_file_base64(temp_audio_path)
            return audio_b64
        except Exception as e:
            print(f"[Warning] 音频提取失败: {e}")
            return None
        finally:
            if 'clip' in locals():
                clip.close()
            if 'temp_audio_path' in locals() and os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)

    def extract_json(self,response):
        try:
            if response is None:
                return ""
            if isinstance(response, (dict, list)):
                return response
            if isinstance(response, bytes):
                response = response.decode("utf-8", errors="ignore")
            if not isinstance(response, str):
                return str(response)

            response = response.strip().replace("```", "")
            if not response:
                return ""

            json_blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", response, flags=re.IGNORECASE | re.DOTALL)
            for block in json_blocks:
                parsed = self._try_parse_json(block)
                if parsed is not None:
                    return parsed

            parsed = self._try_parse_json(response)
            if parsed is not None:
                return parsed

            if 'json' in response.lower():
                response = response.split('json\n')[-1].strip()
                json_res = self._try_parse_json(response)
                if json_res is not None:
                    return json_res
            return response
        except Exception as e:
            print("ERROR:",e)
            return response if isinstance(response, str) else str(response)

    def _try_parse_json(self, text):
        if not isinstance(text, str):
            return None
        cleaned = text.strip()
        if not cleaned:
            return None
        decoder = json.JSONDecoder()
        for i, ch in enumerate(cleaned):
            if ch not in ("{", "["):
                continue
            try:
                obj, _ = decoder.raw_decode(cleaned[i:])
                return obj
            except json.JSONDecodeError:
                continue
        return None

    def _extract_markdown_qa(self, text):
        if not isinstance(text, str):
            return []
        raw = text.strip()
        if not raw:
            return []

        pairs = []
        current_question = None
        current_answer = None

        inline_pair = re.compile(
            r"(?is)^(?:\*\*?)?(?:Q|Question)\s*\d*\s*[:：]\s*(.*?)\s*(?:\*\*?)?\s*[\-—–:]\s*(?:\*\*?)?(?:A|Answer)\s*\d*\s*[:：]\s*(.*?)\s*$"
        )
        question_line = re.compile(
            r"(?is)^\s*(?:\d+\.\d*|\d+)?\s*(?:-\s*)?(?:\*\*?)?\s*(?:Q|Question)\s*\d*\s*[:：]\s*(.*?)\s*(?:\*\*?)?$"
        )
        answer_line = re.compile(
            r"(?is)^\s*(?:\d+\.\d*|\d+)?\s*(?:-\s*)?(?:\*\*?)?\s*(?:A|Answer)\s*\d*\s*[:：]\s*(.*?)\s*(?:\*\*?)?$"
        )

        def _flush_pair():
            if current_question is not None and current_answer is not None:
                q = current_question.strip()
                a = current_answer.strip()
                if q and a:
                    pairs.append({"question": q, "answer": a})

        for line in re.split(r"\r?\n", raw):
            inline_match = inline_pair.match(line.strip())
            if inline_match:
                _flush_pair()
                current_question = inline_match.group(1).strip()
                current_answer = inline_match.group(2).strip()
                _flush_pair()
                current_question = None
                current_answer = None
                continue

            q_match = question_line.match(line)
            if q_match:
                if current_question is not None and current_answer is not None:
                    _flush_pair()
                elif current_question is not None and current_answer is None:
                    current_question = current_question
                current_question = q_match.group(1).strip()
                current_answer = None
                continue

            a_match = answer_line.match(line)
            if a_match:
                if current_question is None:
                    current_question = "What does this answer describe?"
                if current_answer is None:
                    current_answer = a_match.group(1).strip()
                else:
                    current_answer += " " + a_match.group(1).strip()
                _flush_pair()
                current_question = None
                current_answer = None
                continue

            if current_question is not None and current_answer is None:
                stripped = line.strip()
                if stripped:
                    current_question += " " + stripped
                    continue

            if current_question is not None and current_answer is not None:
                stripped = line.strip()
                if stripped:
                    current_answer += " " + stripped

        if current_question is not None and current_answer is not None:
            _flush_pair()

        return pairs

    def _coerce_qa_payload(self, payload):
        if isinstance(payload, str):
            parsed = self.extract_json(payload)
            if not isinstance(parsed, str):
                return self._coerce_qa_payload(parsed)
            pairs = self._extract_markdown_qa(parsed)
            if pairs:
                return {"curiosity_qna": pairs}
            return {"qa_format": "legacy_text", "raw": parsed}

        if isinstance(payload, list):
            pairs = []
            for item in payload:
                if isinstance(item, dict):
                    q = (item.get("question") or item.get("q") or "").strip()
                    a = (item.get("answer") or item.get("a") or "").strip()
                    if q and a:
                        pairs.append({"question": q, "answer": a})
            if pairs:
                return {"curiosity_qna": pairs}

        if isinstance(payload, dict):
            if "curiosity_qna" in payload:
                return payload
            if "qa" in payload and isinstance(payload["qa"], list):
                return {"curiosity_qna": payload["qa"]}
            if "question" in payload and "answer" in payload:
                q = str(payload.get("question", "")).strip()
                a = str(payload.get("answer", "")).strip()
                if q and a:
                    return {"curiosity_qna": [{"question": q, "answer": a}], "qa_format": "question_answer"}
            if "content" in payload and isinstance(payload["content"], str):
                pairs = self._extract_markdown_qa(payload["content"])
                if pairs:
                    return {"curiosity_qna": pairs}
                return {"qa_format": "legacy_text", "raw": payload["content"]}

        return {"qa_format": "legacy_text", "raw": self._payload_to_text(payload)}

    def _payload_to_text(self, obj):
        if isinstance(obj, (dict, list)):
            try:
                return json.dumps(obj, ensure_ascii=False)
            except Exception:
                return str(obj)
        return str(obj)

    def _normalize_caption(self, caption):
        # Accept dict-like JSON from model outputs or tag-like legacy format.
        if isinstance(caption, str):
            caption = caption.strip()
            if caption.startswith(("{", "[")) or caption.endswith("}"):
                parsed = self.extract_json(caption)
                if (
                    isinstance(parsed, (dict, list))
                    and not (
                        isinstance(parsed, dict)
                        and set(parsed.keys()) == {"content"}
                        and "visual_state" in str(parsed.get("content", ""))
                    )
                ):
                    return parsed

            tag_pattern = re.compile(r"\[\s*([^\]\[\n]+?)\s*\]\s*\(?\s*(.*?)\s*(?=\n\[[^\]\[\n]+\s*\]|$)", re.S)
            tags = {}
            for raw_key, raw_value in tag_pattern.findall(caption):
                key = raw_key.strip().strip("\"'[]() \t")
                value = raw_value.strip().rstrip(")")
                if key and value:
                    tags[key] = value
            if tags:
                return tags
        return caption

    def _load_prompt(self, filename, fallback_text):
        return _load_prompt_template(filename, fallback_text)

    def _collect_person_names(self, detected_persons):
        names = []
        if detected_persons:
            for p in detected_persons:
                name = (p.get("name") if isinstance(p, dict) else None)
                if name and name not in names:
                    names.append(name)
        return names

    def _extract_names_from_transcript(self, transcript_context):
        if not transcript_context:
            return []
        transcript_context = str(transcript_context)
        candidates = []
        patterns = [
            r"(?m)^\s*([A-Za-z][A-Za-z0-9_.\-]{1,30})\s*[:：]\s*",
            r"\b([A-Z][A-Za-z]{1,30})\s+(?:said|said to|asks?|answers?|replies?|said to me|said aloud)\b",
            r"\b([A-Z][A-Za-z]{1,30})\s+说\b",
            r"\b([A-Z][A-Za-z]{1,30})\s+说道\b",
        ]
        for pattern in patterns:
            for name in re.findall(pattern, transcript_context):
                if name and name not in candidates:
                    candidates.append(name)
        return candidates

    def _build_subject_name_context(self, subject_name, detected_persons, transcript_context):
        subject = (subject_name or self.egoname or "Subject").strip()
        detected_names = self._collect_person_names(detected_persons)
        transcript_names = self._extract_names_from_transcript(transcript_context)
        ordered_names = []
        for item in [subject] + detected_names + transcript_names:
            if item and item not in ordered_names:
                ordered_names.append(item)
        context = (
            f"The clip is in first-person perspective from {{Subject}}='{subject}'.\\n"
            f"When describing visual actions, attach explicit person names whenever possible. "
            f"Detected person candidates: {ordered_names if ordered_names else '[none]'}; "
            f"raw name hints: {transcript_names if transcript_names else '[none]'};\\n"
            "For all descriptions, prefer outputs like '<Name>: <action>'. "
            "Do not hallucinate names that never appear in transcript or detected candidates."
        )
        if transcript_context:
            context += f"\\nTranscript context:\\n{transcript_context}"
        return context

    def inference(self, video_b64, audio_b64,system_prompt, prompt,detected_persons=None, transcript_context=None, subject_name=None):
        """
        构建多模态 Payload 并向 API 发起请求（采用严谨的音视频分流协议）
        """
        # 分离提取音视频的 Base64
        # video_b64 = self._encode_file_base64(video_clip)
        # audio_b64 = self._extract_audio_base64(video_clip)

        headers = {
            "Content-Type": "application/json",
        }
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"

        base_content_list = []

        # ==========================================
        # 核心修改点：注入人物参考图谱
        # ==========================================
        if detected_persons:
            for p in detected_persons:
                # 只有当包含人物的 Base64 截图时才注入
                if p.get('crop_b64'):
                    base_content_list.append({
                        "type": "text",
                        "text": f"Reference Person Identity: ID=[{p['name']}]"
                    })
                    base_content_list.append(
                        self._add_media_uuid(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{p['crop_b64']}"},
                            },
                            "image",
                        )
                    )

        # 1. 压入视频流
        if video_b64:
            base_content_list.append(
                self._add_media_uuid(
                    {
                        "type": "video_url",
                        "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
                    },
                    "video",
                )
            )
        base_content_list.append({
            "type": "text",
            "text": self._build_subject_name_context(subject_name, detected_persons, transcript_context)
        })
        base_content_list.append({
            "type": "text",
            "text": prompt
        })

        use_audio_first = bool(self.use_audio_in_video and audio_b64)
        audio_marker_index = len(base_content_list) - 1

        with_audio = use_audio_first
        for attempt in (1,):
            content_list = list(base_content_list)
            if with_audio:
                if audio_marker_index >= 0:
                    content_list.insert(
                        audio_marker_index,
                        self._add_media_uuid(
                            {
                                "type": "audio_url",
                                "audio_url": {"url": f"data:audio/wav;base64,{audio_b64}"},
                            },
                            "audio",
                        ),
                    )
            else:
                if not use_audio_first:
                    print("  [Info] 无音频轨传入，将仅依靠画面进行推理。")

            payload = {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": content_list
                    }
                ],
                "temperature": 0.1,
                "max_tokens": 4096,
            }

            try:
                response = requests.post(self.api_url, headers=headers, json=payload, timeout=180)
            except Exception as e:
                print(f"\n❌ 请求异常（尝试 #{attempt}）: {e}")
                return None

            if response.status_code == 200:
                try:
                    response_json = response.json()
                    choices = response_json.get("choices", [])
                    content = None
                    if choices:
                        content = choices[0].get("message", {}).get("content")
                    if isinstance(content, str) and content.strip():
                        print(f"\n✅ 请求成功（尝试 #{attempt}）！模型回复：")
                        print(content)
                        return content
                    print(f"\n⚠️ 请求返回空文本（尝试 #{attempt}）: {response.text}")
                    return None
                except Exception as e:
                    print("解析 JSON 失败，原始返回为：\n", response.text)
                    print("解析错误:", e)
                    return None

            print(f"\n❌ 请求失败！HTTP 状态码: {response.status_code}（尝试 #{attempt}）")
            print("服务器返回的错误详情：\n", response.text)

            return None

        return None

    def reflect_on_clip(
        self,
        video_b64,
        audio_b64,
        timestamp,
        image_filepath,
        detected_persons=None,
        current_day="Day1",
        transcript_context=None,
        subject_name=None,
    ):
        """
        核心反思流程：视频片段输入 -> 深度多模态感知 -> 事实提取与提问 -> 存储至文件
        """
        # 1. 提取 Fact (Caption)
        system_prompt_fact = '''You are a concise multimodal captioning module. Transform the video, audio, and transcript context into a compact factual caption with separate visual, audio, and overall-caption fields. Avoid verbose frame-by-frame visual descriptions and avoid full ASR unless exact wording is essential.'''

        # 提取检测到的人物名字列表，用于注入到提示词中
        detected_names = []
        if detected_persons:
            detected_names = [p['name'] for p in detected_persons if p.get('name')]

        prompt_fact = self._load_prompt(
            "extract_caption.txt",
            "Please describe this video clip in the exact tag format: "
            "[visual](...) [audio](...) [overall caption](...).",
        )
        prompt_fact = prompt_fact.replace("{EGONAME}", self.egoname)
        # 动态注入检测到的人物名单
        prompt_fact = prompt_fact.replace("{DETECTED_PERSONS_LIST}", str(detected_names))

        print(f"[{timestamp}s] Extracting Fact (Caption)...")
        prompt_fact = (
            f"{prompt_fact}\\n"
            "First-person instruction: Treat this as a first-person perspective video from {Subject}. "
            "Use explicit person names in the caption whenever possible and ground names with transcript context.\\n"
            f"{transcript_context or ''}"
        )
        # 将 detected_persons 透传给 inference 方法，以便底层将其图片加入 Payload
        raw_fact = self.inference(
            video_b64,
            audio_b64,
            system_prompt_fact,
            prompt_fact,
            detected_persons=detected_persons,
            transcript_context=transcript_context,
            subject_name=subject_name or self.egoname,
        )

        # 使用健壮的解析器提取 JSON
        fact = self.extract_json(raw_fact)
        fact = self._normalize_caption(fact)
        # if hasattr(self, 'extract_json') else raw_fact

        # 2. 提取 Imagination (QA -> 状态预测)
        print(f"[{timestamp}s] Generating Imagination (Prediction)...")
        qa, predict = self._imagination(
            video_b64,
            audio_b64,
            fact,
            detected_persons=detected_persons,
            transcript_context=transcript_context,
            subject_name=subject_name or self.egoname,
        )

        # 3. 整合数据结构
        new_memory_node = {
            "current_day":current_day,
            "timestamp": timestamp,
            "image_filepath": image_filepath,
            "fact_caption": fact,
            "qa": qa,
            "predict": predict
        }

        # 4. 更新内存中的列表
        self.eposide_memory.append(new_memory_node)

        # 5. 持久化保存到 JSONL 文件
        self._save_to_disk(new_memory_node)

        return new_memory_node
    def _imagination(
        self,
        video_b64,
        audio_b64,
        caption=None,
        detected_persons=None,
        transcript_context=None,
        subject_name=None,
        return_full=False,
    ):
        """
        Args:
            return_full: when True, return (caption, qa, predict);
            otherwise keep backward-compatible (qa, predict).
        """

        qa_system_prompt = (
            "You are a curiosity-driven multimodal memory encoder. Generate evidence-based "
            "questions and answers that explore concrete details, causes, interactions, and significance."
        )
        caption_hint = self._payload_to_text(caption)
        qa_prompt = self._load_prompt(
            "ask_questions.txt",
            "Generate 3 to 5 evidence-based curiosity question-answer pairs as strict JSON.",
        )
        qa_prompt = (
            f"{qa_prompt}\n\nObserved factual caption:\n{caption_hint}\n\n"
            "Use the video, audio, and transcript context as the evidence source."
        )
        qa_response = self.inference(
            video_b64,
            audio_b64,
            qa_system_prompt,
            qa_prompt,
            detected_persons=detected_persons,
            transcript_context=transcript_context,
            subject_name=subject_name,
        )
        qa = self._coerce_qa_payload(self.extract_json(qa_response))

        prediction_system_prompt = (
            "You are a short-horizon multimodal predictor. Predict only the immediate next event "
            "from the observed evidence and return the requested strict JSON."
        )
        prediction_prompt = self._load_prompt(
            "predict.txt",
            "Predict what will happen in the next 1 to 5 seconds as strict JSON.",
        )
        prediction_prompt = prediction_prompt.replace(
            "[INSERT_FACT_CAPTION_JSON_HERE]", caption_hint
        ).replace(
            "[INSERT_STAGE_1_QNA_JSON_HERE]", json.dumps(qa, ensure_ascii=False)
        )
        prediction_response = self.inference(
            video_b64,
            audio_b64,
            prediction_system_prompt,
            prediction_prompt,
            detected_persons=detected_persons,
            transcript_context=transcript_context,
            subject_name=subject_name,
        )
        prediction_payload = self.extract_json(prediction_response)
        if isinstance(prediction_payload, dict):
            predict = (
                prediction_payload.get("future_prediction")
                or prediction_payload.get("prediction")
                or prediction_payload.get("predict")
                or prediction_payload.get("future_state")
                or prediction_payload.get("predicted_event")
                or ""
            )
        else:
            predict = prediction_payload or ""
        if return_full:
            return caption, qa, predict
        return qa,predict

    def _save_to_disk(self, memory_node):
        """将单个记忆节点以 JSON Lines 格式追加到文件末尾"""
        with open(self.output_log, 'a', encoding='utf-8') as f:
            json_str = json.dumps(memory_node, ensure_ascii=False)
            f.write(json_str + '\n')
        print(f"[Log] Successfully saved memory node for timestamp {memory_node['timestamp']}s to {self.output_log}")
