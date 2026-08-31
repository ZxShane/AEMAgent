#!/usr/bin/env python3
import argparse
import base64
import concurrent.futures
import json
import logging
import os
import site
import re
import subprocess
import sys
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

_user_site = site.getusersitepackages()
if _user_site and _user_site in sys.path:
    try:
        sys.path.remove(_user_site)
    except ValueError:
        pass

try:
    from moviepy import VideoFileClip
except ModuleNotFoundError:
    VideoFileClip = None

try:
    from agent_base.omni import QwenOmniVideoReflector
    _AGENT_IMPORT_ERROR = None
except Exception as _e:
    QwenOmniVideoReflector = None
    _AGENT_IMPORT_ERROR = _e
from project_temp import configure_project_temp

configure_project_temp()


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLIT_ROOT = os.environ.get("AEM_EVENT_ROOT", os.path.join(CURRENT_DIR, "output", "events"))
DEFAULT_TRANSCRIPT_ROOT = os.environ.get("AEM_TRANSCRIPT_ROOT", os.path.join(CURRENT_DIR, "data", "transcripts"))
DEFAULT_OUTPUT_PATH = os.environ.get("AEM_EPISODIC_OUTPUT", os.path.join(CURRENT_DIR, "output", "episodic_memory.jsonl"))
DEFAULT_FRAME_ROOT = os.environ.get("AEM_VISUAL_MEMORY_ROOT", os.path.join(CURRENT_DIR, "output", "visual_memory"))
DEFAULT_OMNI_API_URL = os.environ.get(
    "AEM_OMNI_API_URL",
    "http://127.0.0.1:8010/v1/chat/completions",
)
DEFAULT_SGLANG_MODEL_PATH = os.environ.get("AEM_OMNI_MODEL_PATH", os.path.join(CURRENT_DIR, "models", "omni-model"))
DEFAULT_SGLANG_PYTHON = os.environ.get("AEM_SGLANG_PYTHON")
DEFAULT_SGLANG_HOST = "127.0.0.1"
DEFAULT_SGLANG_PORT = 8000

EGO_FOLDER_BY_NAME = {
    "jake": "A1_JAKE",
    "alice": "A2_ALICE",
    "tasha": "A3_TASHA",
    "lucia": "A4_LUCIA",
    "katrina": "A5_KATRINA",
    "shure": "A6_SHURE",
}


@dataclass
class EventRecord:
    raw: Dict[str, Any]
    split_day_dir: str


@dataclass
class EventTask:
    event_id: Optional[int]
    ego_name: str
    day: str
    event_video_path: str
    representative_frame_path: Optional[str]
    event_time_label: str
    start_sec: float
    end_sec: float
    transcript_files: List[str]
    source_video_chunk: Optional[str]
    raw_event: Dict[str, Any]
    transcript_context: str
    no_audio: bool


    # 便于后续序列化输出
    def as_result_dict(
        self,
        caption: Any,
        prediction: Any,
        qa: Any,
    ) -> Dict[str, Any]:
        return {
            "ego_name": self.ego_name,
            "day": self.day,
            "event_id": self.event_id,
            "event_video_path": self.event_video_path,
            "representative_frame_path": self.representative_frame_path,
            "event_time_label": self.event_time_label,
            "start_time_absolute": self.raw_event.get("start_time_absolute"),
            "end_time_absolute": self.raw_event.get("end_time_absolute"),
            "transcript_files": [os.path.basename(p) for p in self.transcript_files],
            "transcript_context": self.transcript_context,
            "caption": caption,
            "predict": prediction,
            "prediction": prediction,
            "qa": qa,
        }


def setup_logger(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def _bool_str(value: Optional[str]) -> str:
    return "yes" if value else "no"


def _sglang_api_url(host: str, port: int) -> str:
    return f"http://{host}:{port}/v1/chat/completions"


def _wait_for_sglang_server(api_url: str, timeout_sec: int = 120, poll_sec: float = 1.0) -> bool:
    targets = [
        api_url.replace("/v1/chat/completions", "/v1/models"),
        api_url.replace("/v1/chat/completions", "/v1/models/"),
        api_url.replace("/v1/chat/completions", "/health_generate"),
        api_url.replace("/v1/chat/completions", "/get_model_info"),
    ]
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            import urllib.request

            for target in targets:
                with urllib.request.urlopen(target, timeout=3) as resp:
                    if 200 <= resp.status < 300:
                        return True
        except Exception:
            pass
        time.sleep(poll_sec)
    return False


def _sglang_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("sglang") is not None
    except Exception:
        return False


def _has_sglang_launch_server(python_path: str) -> bool:
    try:
        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        proc = subprocess.run(
            [
                python_path,
                "-c",
                "import importlib.util; import sys; sys.exit(0 if importlib.util.find_spec('sglang.launch_server') else 1)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _launch_sglang_server(
    python_path: str,
    model_path: str,
    host: str,
    port: int,
    dtype: str,
    tensor_parallel_size: int,
    disable_cudnn_check: bool,
    kv_cache_dtype: Optional[str],
    max_running_requests: int,
    trust_remote_code: bool,
    extra_sglang_args: Optional[List[str]],
    log_path: str,
) -> Tuple[subprocess.Popen, object]:
    cmd = [
        python_path,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--max-running-requests",
        str(max_running_requests),
    ]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if kv_cache_dtype:
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])
    normalized_sglang_args: List[str] = []
    if extra_sglang_args:
        i = 0
        while i < len(extra_sglang_args):
            arg = extra_sglang_args[i]
            if arg == "--max-context-len" and i + 1 < len(extra_sglang_args):
                logging.info("sglang extra arg --max-context-len is deprecated; convert to --context-length.")
                normalized_sglang_args.extend(["--context-length", extra_sglang_args[i + 1]])
                i += 2
                continue
            if arg.startswith("--max-context-len="):
                logging.info("sglang extra arg --max-context-len is deprecated; convert to --context-length.")
                normalized_sglang_args.append(arg.replace("--max-context-len=", "--context-length=", 1))
                i += 1
                continue
            normalized_sglang_args.append(arg)
            i += 1

    if normalized_sglang_args:
        cmd.extend(normalized_sglang_args)

    log_f = open(log_path, "a", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    if disable_cudnn_check:
        env["SGLANG_DISABLE_CUDNN_CHECK"] = "1"
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    return proc, log_f


def _shutdown_sglang_server(proc: Optional[subprocess.Popen], log_f, keep: bool) -> None:
    if proc is None:
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
        return

    if keep:
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
        logging.info("keep-sglang-server enabled; server is kept running.")
        return

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass


def parse_time_token(token: Any) -> Optional[float]:
    if token is None:
        return None
    text = str(token).strip()
    if not text:
        return None

    # HH:MM:SS,mmm or HH:MM:SS.mmm
    m = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})(?:[.,](\d{1,3}))?$", text)
    if m:
        h = int(m.group(1))
        minute = int(m.group(2))
        sec = int(m.group(3))
        ms_raw = m.group(4) or "0"
        ms = int(ms_raw) / (10 ** len(ms_raw))
        return h * 3600 + minute * 60 + sec + ms

    digits = re.sub(r"\D", "", text)
    if not digits:
        return None

    # DINO split format: HHMMSSFF (FF centi-seconds)
    if len(digits) >= 6:
        ff = int(digits[-2:]) / 100.0
        sec = int(digits[-4:-2])
        minute = int(digits[-6:-4])
        hour = int(digits[:-6]) if len(digits) > 6 else 0
        return hour * 3600 + minute * 60 + sec + ff

    return None


def parse_event_time_range(record: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], str]:
    start = (
        parse_time_token(record.get("start_time_absolute"))
        if record.get("start_time_absolute") is not None
        else None
    )
    end = (
        parse_time_token(record.get("end_time_absolute"))
        if record.get("end_time_absolute") is not None
        else None
    )
    if start is not None and end is not None:
        label = str(record.get("event_time_label", f"{start} to {end}"))
        return start, end, label

    event_time_label = str(record.get("event_time_label", ""))
    if "to" in event_time_label:
        left, right = event_time_label.split("to", 1)
        start = parse_time_token(left.strip())
        end = parse_time_token(right.strip())
        return start, end, event_time_label

    return None, None, event_time_label


def infer_subject_folder(
    ego_name: Optional[str],
    source_video_chunk: Optional[str],
    fallback_ego_dir: str,
) -> str:
    if ego_name:
        mapped = EGO_FOLDER_BY_NAME.get(str(ego_name).strip().lower())
        if mapped:
            return mapped

    if source_video_chunk:
        stem = os.path.basename(source_video_chunk)
        stem = os.path.splitext(stem)[0]
        parts = stem.split("_")
        if len(parts) >= 3:
            # Patterns like DAY4_SUBJECT_01_10482000
            if len(parts) >= 4 and parts[-1].isdigit():
                return f"{parts[1]}_{parts[2]}"
            # Fallback: DAY4_SUBJECT_01
            if len(parts[1:]) >= 2:
                return f"{parts[1]}_{parts[2]}" if parts[1].startswith("A") and parts[2].isalpha() else "_".join(parts[1:2])

    if fallback_ego_dir in EGO_FOLDER_BY_NAME.values():
        return fallback_ego_dir

    return fallback_ego_dir


def parse_srt_timestamp_to_sec(ts: str) -> float:
    h, m, s_ms = ts.split(":")
    s, ms = s_ms.replace(",", ".").split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_file_start_time(path: str) -> Optional[float]:
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(\d{8})$", stem)
    if not m:
        return None
    return parse_time_token(m.group(1))


def locate_transcript_files(transcript_root: str, subject_folder: str, day: str) -> List[str]:
    candidate_root = os.path.join(transcript_root, subject_folder, day)
    if os.path.isdir(candidate_root):
        files = sorted(
            f
            for f in os.listdir(candidate_root)
            if f.lower().endswith(".srt")
        )
        return [os.path.join(candidate_root, f) for f in files]

    fallback_root = os.path.join(transcript_root, subject_folder)
    if os.path.isdir(fallback_root):
        return sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(fallback_root)
            for f in fs
            if f.lower().endswith(".srt")
        )
    return []


def pick_transcripts_for_window(
    transcript_root: str,
    subject_folder: str,
    day: str,
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> List[str]:
    all_files = locate_transcript_files(transcript_root, subject_folder, day)
    if not all_files:
        return []

    if start_sec is None or end_sec is None:
        return all_files

    chosen: List[str] = []
    for path in all_files:
        file_start = parse_file_start_time(path)
        if file_start is None:
            continue
        file_end = file_start + 3600
        if not (file_end < start_sec or file_start > end_sec):
            chosen.append(path)
    if chosen:
        return chosen

    # Fallback: nearest hour file.
    if start_sec is not None:
        nearest = min(
            all_files,
            key=lambda x: abs((parse_file_start_time(x) or 0.0) - start_sec),
        )
        return [nearest]
    return all_files[:1]


def extract_transcript_between(
    transcript_paths: Iterable[str],
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> str:
    if start_sec is None or end_sec is None:
        return ""

    pattern = re.compile(r"(\d{2}:\d{2}:\d{2}[\.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[\.,]\d{3})")
    chunks: List[str] = []

    for path in transcript_paths:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.read().splitlines()
        except OSError:
            continue

        file_start = parse_file_start_time(path)
        idx = 0
        while idx < len(lines):
            line = lines[idx].strip()
            match = pattern.match(line)
            if not match:
                idx += 1
                continue

            seg_start = parse_srt_timestamp_to_sec(match.group(1))
            seg_end = parse_srt_timestamp_to_sec(match.group(2))
            if file_start is not None and seg_start < file_start - 1800:
                seg_start += file_start
                seg_end += file_start
            overlap = not (seg_end < start_sec or seg_start > end_sec)

            idx += 1
            seg_text: List[str] = []
            while idx < len(lines) and lines[idx].strip():
                text = lines[idx].strip()
                if not text.isdigit():
                    seg_text.append(text)
                idx += 1
            if overlap and seg_text:
                chunks.append(f"[{os.path.basename(path)}] {' / '.join(seg_text)}")

            while idx < len(lines) and not lines[idx].strip():
                idx += 1

    return "\n".join(chunks)


def encode_file_to_b64(path: str) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None


def save_representative_frame(video_path: str, frame_root: str, ego_name: str, day: str) -> Optional[str]:
    """Save the temporal midpoint frame used as visual memory."""
    if VideoFileClip is None:
        logging.warning("MoviePy is unavailable; representative frame was not created for %s", video_path)
        return None
    target_dir = os.path.join(frame_root, ego_name, day)
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, f"{os.path.splitext(os.path.basename(video_path))[0]}.jpg")
    if os.path.exists(target):
        return target
    clip = None
    try:
        clip = VideoFileClip(video_path)
        duration = float(getattr(clip, "duration", 0.0) or 0.0)
        frame_time = max(0.0, min(duration * 0.5, max(0.0, duration - 1e-3)))
        clip.save_frame(target, t=frame_time)
        return target
    except Exception as exc:
        logging.warning("Failed to save representative frame for %s: %s", video_path, exc)
        return None
    finally:
        if clip is not None:
            clip.close()
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_audio_b64(video_path: str) -> Optional[str]:
    if VideoFileClip is None:
        raise RuntimeError("moviepy is required to extract audio. Install moviepy or run with --no-audio.")

    if not video_path or not os.path.exists(video_path):
        return None

    clip = None
    temp_audio = None
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            return None
        import tempfile

        fd, temp_audio = tempfile.mkstemp(suffix=".wav")
        import os as _os

        _os.close(fd)
        clip.audio.write_audiofile(temp_audio, logger=None)
        with open(temp_audio, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        logging.exception("Failed extracting audio from clip: %s", video_path)
        return None
    finally:
        if clip is not None:
            try:
                clip.close()
            except Exception:
                pass
        if temp_audio and os.path.exists(temp_audio):
            try:
                os.remove(temp_audio)
            except Exception:
                pass


def resolve_event_video_path(record: Dict[str, Any], split_day_dir: str) -> Optional[str]:
    event_path = str(record.get("event_video_path") or "").strip()
    if event_path and os.path.exists(event_path):
        return event_path

    if event_path:
        local_candidate = os.path.join(split_day_dir, "clips", os.path.basename(event_path))
        if os.path.exists(local_candidate):
            return local_candidate

    # Last resort: scan clips by basename if present in record.
    source_video_chunk = str(record.get("source_video_chunk") or "").strip()
    if source_video_chunk:
        local_candidate = os.path.join(split_day_dir, "clips", source_video_chunk)
        if os.path.exists(local_candidate):
            return local_candidate

    return None


def iter_event_records(split_root: str, ego_filter: Optional[List[str]], day_filter: Optional[List[str]]) -> Iterable[EventRecord]:
    if not os.path.isdir(split_root):
        raise FileNotFoundError(f"split_root not found: {split_root}")

    ego_dirs = sorted(
        os.path.join(split_root, d)
        for d in os.listdir(split_root)
        if os.path.isdir(os.path.join(split_root, d)) and d != "scripts"
    )
    for ego_dir in ego_dirs:
        ego_name = os.path.basename(ego_dir)
        if ego_filter and ego_name not in ego_filter and ego_name.lower() not in [e.lower() for e in ego_filter]:
            continue

        day_dirs = sorted(
            os.path.join(ego_dir, d)
            for d in os.listdir(ego_dir)
            if os.path.isdir(os.path.join(ego_dir, d)) and d.startswith("DAY")
        )
        for day_dir in day_dirs:
            day_name = os.path.basename(day_dir)
            if day_filter and day_name not in day_filter and day_name.lower() not in [d.lower() for d in day_filter]:
                continue
            split_file = os.path.join(day_dir, "event_splits.jsonl")
            if not os.path.exists(split_file):
                continue
            with open(split_file, "r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, start=1):
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        logging.warning("Invalid JSON at %s:%s", split_file, line_no)
                        continue
                    if not isinstance(obj, dict):
                        continue
                    yield EventRecord(raw=obj, split_day_dir=day_dir)


def _preview_text(value: Any, max_chars: int = 80) -> str:
    if isinstance(value, str):
        return value[:max_chars]
    try:
        return json.dumps(value, ensure_ascii=False)[:max_chars]
    except Exception:
        return str(value)[:max_chars]


def _event_key_from_fields(
    ego_name: Any,
    day: Any,
    event_id: Any,
    event_time_label: Any,
    event_video_path: Any,
) -> Tuple[str, str, str, str, str]:
    return (
        str(ego_name or "").strip(),
        str(day or "").strip(),
        str(event_id or "").strip(),
        str(event_time_label or "").strip(),
        os.path.abspath(str(event_video_path or "")).strip(),
    )


def event_key_from_task(task: EventTask) -> Tuple[str, str, str, str, str]:
    return _event_key_from_fields(
        task.ego_name,
        task.day,
        task.event_id,
        task.event_time_label,
        task.event_video_path,
    )


def event_key_from_result(result: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    return _event_key_from_fields(
        result.get("ego_name"),
        result.get("day"),
        result.get("event_id"),
        result.get("event_time_label"),
        result.get("event_video_path"),
    )


def load_completed_event_keys(output_path: str) -> set[Tuple[str, str, str, str, str]]:
    completed = set()
    if not os.path.exists(output_path):
        return completed

    with open(output_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logging.warning("Ignore malformed resume line %s in %s", line_no, output_path)
                continue
            if isinstance(obj, dict):
                completed.add(event_key_from_result(obj))
    return completed


def build_event_task(
    event: EventRecord,
    transcript_root: str,
    frame_root: str,
    no_audio: bool,
) -> Optional[EventTask]:
    record = event.raw
    day = str(record.get("day") or "UNKNOWN").strip()
    ego_name = str(
        record.get("ego_name")
        or os.path.basename(os.path.dirname(event.split_day_dir))
    )
    source_chunk = record.get("source_video_chunk")
    subject_folder = infer_subject_folder(
        ego_name,
        str(source_chunk) if source_chunk else None,
        os.path.basename(os.path.dirname(event.split_day_dir)),
    )
    event_video_path = resolve_event_video_path(record, event.split_day_dir)
    if not event_video_path:
        logging.warning("Skip event due missing event_video_path: %s", record.get("event_video_path"))
        return None

    start_sec, end_sec, label = parse_event_time_range(record)
    if start_sec is None or end_sec is None:
        logging.warning("Skip event due time parse failure: %s", label)
        return None

    transcript_files = pick_transcripts_for_window(
        transcript_root,
        subject_folder,
        day,
        start_sec,
        end_sec,
    )
    transcript_context = extract_transcript_between(transcript_files, start_sec, end_sec)
    representative_frame_path = save_representative_frame(
        event_video_path, frame_root, ego_name, day
    )

    return EventTask(
        event_id=record.get("event_id"),
        ego_name=ego_name,
        day=day,
        event_video_path=event_video_path,
        representative_frame_path=representative_frame_path,
        event_time_label=label,
        start_sec=start_sec,
        end_sec=end_sec,
        transcript_files=transcript_files,
        source_video_chunk=str(source_chunk) if source_chunk else None,
        raw_event=record,
        transcript_context=transcript_context,
        no_audio=no_audio,
    )


def parse_caption_predict(memory_node: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    def _extract_first_dict_value(value: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
        for key in keys:
            if key in value and value[key] is not None:
                candidate = value[key]
                if candidate is not None and candidate != "":
                    return candidate
        return None

    def _parse_tagged_fact(value: str) -> Any:
        if not isinstance(value, str):
            return value
        raw = value.strip()
        if not raw:
            return value
        pattern = re.compile(r"\[\s*([^\]\[\n]+?)\s*\]\s*\(?\s*(.*?)\s*(?=\n\[[^\]\[\n]+\s*\]|$)", re.S)
        tags = {}
        for raw_key, raw_content in pattern.findall(raw):
            key = raw_key.strip().strip("\"'()[] \t")
            content = raw_content.strip().rstrip(")")
            if key and content:
                tags[key] = content
        return tags if tags else value

    def _extract_markdown_qa(text: str) -> Any:
        if not isinstance(text, str):
            return text
        raw = text.strip()
        if not raw:
            return []

        pairs: List[Dict[str, str]] = []
        current_question: Optional[str] = None
        current_answer: Optional[str] = None

        inline_pair = re.compile(
            r"(?is)^\s*(?:-\s*)?(?:\*\*?)?(?:Q|Question)\s*\d*\s*[:：]\s*(.*?)\s*(?:\*\*?)?\s*[-—–:]\s*(?:\*\*?)?(?:A|Answer)\s*\d*\s*[:：]\s*(.*?)\s*$"
        )
        question_line = re.compile(
            r"(?is)^\s*(?:\d+\.?\d*\s*)?(?:-\s*)?(?:\*\*?)?(?:Q|Question)\s*\d*\s*[:：]\s*(.*?)\s*(?:\*\*?)?$"
        )
        answer_line = re.compile(
            r"(?is)^\s*(?:\d+\.?\d*\s*)?(?:-\s*)?(?:\*\*?)?(?:A|Answer)\s*\d*\s*[:：]\s*(.*?)\s*(?:\*\*?)?$"
        )

        def flush_pair() -> None:
            if current_question is not None and current_answer is not None:
                q = current_question.strip()
                a = current_answer.strip()
                if q and a:
                    pairs.append({"question": q, "answer": a})

        for line in re.split(r"\r?\n", raw):
            line = line.strip()
            if not line:
                continue

            inline_match = inline_pair.match(line)
            if inline_match:
                flush_pair()
                q = (inline_match.group(1) or "").strip()
                a = (inline_match.group(2) or "").strip()
                if q and a:
                    pairs.append({"question": q, "answer": a})
                current_question = None
                current_answer = None
                continue

            q_match = question_line.match(line)
            if q_match:
                flush_pair()
                current_question = (q_match.group(1) or "").strip()
                current_answer = None
                continue

            a_match = answer_line.match(line)
            if a_match:
                if current_question is None:
                    current_question = "What is shown in this clip?"
                if current_answer is None:
                    current_answer = (a_match.group(1) or "").strip()
                else:
                    current_answer += " " + (a_match.group(1) or "").strip()
                flush_pair()
                current_question = None
                current_answer = None
                continue

            if current_question is not None and current_answer is None:
                current_question += " " + line
            elif current_question is not None and current_answer is not None:
                current_answer += " " + line

        flush_pair()

        return pairs

    def _coerce_json_str(value: str) -> Any:
        try:
            return json.loads(value)
        except Exception:
            text = value.strip()
            if not text:
                return ""
            if not isinstance(text, str):
                return str(text)
            blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
            for block in blocks:
                try:
                    return json.loads(block)
                except Exception:
                    pass
            if text.startswith("{") or text.startswith("["):
                return text
            return text

    def _normalize(value: Any) -> Any:
        if value is None:
            return ""
        if isinstance(value, (dict, list, tuple)):
            return value
        if isinstance(value, str):
            parsed = _coerce_json_str(value)
            return parsed
        return value

    def _coerce_qa_pairs(value: Any) -> Any:
        def _normalize_pairs(items: Any) -> List[Dict[str, str]]:
            if not isinstance(items, list):
                return []
            pairs: List[Dict[str, str]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                q = str(item.get("question") or item.get("q") or "").strip()
                a = str(item.get("answer") or item.get("a") or "").strip()
                if q and a:
                    pairs.append({"question": q, "answer": a})
            return pairs

        if isinstance(value, dict):
            if "curiosity_qna" in value and isinstance(value.get("curiosity_qna"), list):
                pairs = _normalize_pairs(value.get("curiosity_qna"))
                if pairs:
                    return {"curiosity_qna": pairs}
            for key in ("qa", "qna", "question_answer", "question_answer_pairs"):
                if key in value and isinstance(value[key], list):
                    pairs = _normalize_pairs(value[key])
                    if pairs:
                        return {"curiosity_qna": pairs}
            if "question" in value and "answer" in value:
                q = str(value.get("question", "")).strip()
                a = str(value.get("answer", "")).strip()
                if q and a:
                    return {"curiosity_qna": [{"question": q, "answer": a}]}
            for key in ("content", "text"):
                if key in value and isinstance(value[key], str):
                    inner = _coerce_json_str(value[key])
                    if not isinstance(inner, str):
                        return _coerce_qa_pairs(inner)
                    pairs = _extract_markdown_qa(inner)
                    if pairs:
                        return {"curiosity_qna": pairs}
            return {"qa_format": "legacy_obj", "raw": value}

        if isinstance(value, list):
            pairs = _normalize_pairs(value)
            if pairs:
                return {"curiosity_qna": pairs}
            return {"qa_format": "legacy_obj", "raw": value}

        if isinstance(value, str):
            parsed = _coerce_json_str(value)
            if not isinstance(parsed, str):
                return _coerce_qa_pairs(parsed)
            pairs = _extract_markdown_qa(parsed)
            if pairs:
                return {"curiosity_qna": pairs}
            return {"qa_format": "legacy_text", "raw": parsed}

        return {"qa_format": "legacy", "raw": _normalize(value)}

    caption = memory_node.get("fact_caption")
    if isinstance(caption, str) and not caption.strip():
        caption = None
    if caption is None:
        caption = memory_node.get("fact") or memory_node.get("caption")
    if caption is None:
        caption = memory_node.get("visual_state") or memory_node.get("content")
    if isinstance(caption, str):
        caption = _parse_tagged_fact(caption)
    if not isinstance(caption, dict) and isinstance(caption, str):
        caption = _coerce_json_str(caption)

    prediction = memory_node.get("prediciton") or memory_node.get("prediction") or memory_node.get("predict") or memory_node.get("future_state") or memory_node.get("future_prediction")
    if prediction is None:
        prediction = memory_node.get("future_event") or memory_node.get("next_event")

    qa = memory_node.get("qa") or memory_node.get("qna") or memory_node.get("question_answer") or memory_node.get("question_answer_pairs")
    if isinstance(qa, str):
        qa = _coerce_json_str(qa)
    qa = _coerce_qa_pairs(qa)

    if isinstance(prediction, dict):
        prediction_candidate = _extract_first_dict_value(
            prediction,
            (
                "content",
                "text",
                "predicted_event",
                "future_event",
                "future_state",
                "prediction",
                "predict",
            ),
        )
        if prediction_candidate is not None:
            prediction = prediction_candidate

    if isinstance(qa, dict):
        qa_candidate = _extract_first_dict_value(
            qa,
            (
                "curiosity_qna",
                "content",
                "text",
                "qa",
                "qna",
                "question_answer",
                "question_answer_pairs",
            ),
        )
        if qa_candidate is not None:
            qa = qa_candidate

    # Fallback path for legacy packaging: everything packed in one json object.
    if prediction in (None, "") and isinstance(caption, dict):
        prediction = _extract_first_dict_value(
            caption,
            ("future_prediction", "future_state", "prediction", "predict"),
        )
    if qa in (None, "") and isinstance(caption, dict):
        qa = _extract_first_dict_value(
            caption,
            ("curiosity_qna", "qa", "qna", "question_answer"),
        )
    if isinstance(qa, dict) and isinstance(caption, dict) and not qa.get("curiosity_qna"):
        # Some legacy payloads put structured QA in nested raw text.
        inner = _coerce_qa_pairs(caption)
        if isinstance(inner, dict) and inner.get("curiosity_qna"):
            qa = inner

    return _normalize(caption), _normalize(prediction), _normalize(qa)


def run_one_task(
    task: EventTask,
    api_url: str,
    model_name: str,
    omni_output_log: str,
    worker_id: int,
    max_retries: int = 0,
    unique_media_uuid: bool = True,
) -> Dict[str, Any]:
    if QwenOmniVideoReflector is None:
        return {
            "ok": False,
            "event_video_path": task.event_video_path,
            "error": f"QwenOmniVideoReflector unavailable: {_AGENT_IMPORT_ERROR}",
        }

    event_video_b64 = encode_file_to_b64(task.event_video_path)
    if event_video_b64 is None:
        return {"ok": False, "event_video_path": task.event_video_path, "error": "video read failed"}

    event_audio_b64 = None
    if not task.no_audio:
        event_audio_b64 = extract_audio_b64(task.event_video_path)

    detected_persons = [
        {
            "name": task.ego_name,
            "image_rgb": None,
            "relations": task.transcript_context,
            "crop_b64": None,
            "image_path": task.representative_frame_path or task.event_video_path,
        }
    ]

    # 每个并发线程自己的 omni 客户端和日志，避免跨线程日志竞争
    thread_log = f"{omni_output_log}.worker_{worker_id}"
    omni = QwenOmniVideoReflector(
        api_url=api_url,
        model_name=model_name,
        output_log=thread_log,
        use_audio_in_video=(not task.no_audio),
        unique_media_uuid=unique_media_uuid,
    )

    last_error: Optional[str] = None
    for attempt in range(1, max_retries + 2):
        try:
            try:
                memory_node = omni.reflect_on_clip(
                    video_b64=event_video_b64,
                    audio_b64=event_audio_b64,
                    timestamp=task.event_time_label,
                    image_filepath=task.representative_frame_path or task.event_video_path,
                    detected_persons=detected_persons,
                    current_day=task.day,
                    transcript_context=task.transcript_context,
                    subject_name=task.ego_name,
                )
            except TypeError:
                memory_node = omni.reflect_on_clip(
                    video_b64=event_video_b64,
                    audio_b64=event_audio_b64,
                    timestamp=task.event_time_label,
                    image_filepath=task.representative_frame_path or task.event_video_path,
                    detected_persons=detected_persons,
                    current_day=task.day,
                    subject_name=task.ego_name,
                )

            if not memory_node:
                return {"ok": False, "event_video_path": task.event_video_path, "error": "empty response"}

            caption, prediction, qa = parse_caption_predict(memory_node)
            return {
                "ok": True,
                "event": task.as_result_dict(
                    caption=caption,
                    prediction=prediction,
                    qa=qa,
                ),
            }
        except Exception as exc:
            last_error = str(exc)
            logging.warning("Task failed (event=%s, attempt=%s): %s", task.event_video_path, attempt, last_error)
            if attempt > max_retries:
                return {"ok": False, "event_video_path": task.event_video_path, "error": last_error}
    return {"ok": False, "event_video_path": task.event_video_path, "error": str(last_error)}


def run():
    parser = argparse.ArgumentParser(
        description="Generate caption and predict for each dino-split event using qwen3-omni",
        epilog=(
            "Suggested local launch (sglang):\n"
            "python -m sglang.launch_server --model-path /path/to/Qwen3-Omni-30B-Instruct "
            "--trust-remote-code --host 127.0.0.1 --port 8010 --dtype bfloat16 "
            "--tensor-parallel-size 1 --max-running-requests 128"
        ),
    )
    parser.add_argument("--split-root", default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--transcript-root", default=DEFAULT_TRANSCRIPT_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--frame-root", default=DEFAULT_FRAME_ROOT, help="Directory for representative visual-memory frames")
    parser.add_argument("--api-url", default=DEFAULT_OMNI_API_URL, help="Override API endpoint '/v1/chat/completions'")
    parser.add_argument("--model-name", default=os.environ.get("AEM_OMNI_MODEL", "Qwen3-Omni-30B-A3B"))
    parser.add_argument("--launch-sglang", action="store_true", default=False, help="Start local sglang server automatically")
    parser.add_argument("--no-sglang-launch", dest="launch_sglang", action="store_false", help="Use external API server only")
    parser.add_argument("--sglang-python", default=DEFAULT_SGLANG_PYTHON, help="Python interpreter to launch sglang server with (defaults to AEM_SGLANG_PYTHON)")
    parser.add_argument("--sglang-model-path", default=DEFAULT_SGLANG_MODEL_PATH, help="Model path for python -m sglang.launch_server")
    parser.add_argument("--sglang-host", default=DEFAULT_SGLANG_HOST)
    parser.add_argument("--sglang-port", type=int, default=DEFAULT_SGLANG_PORT)
    parser.add_argument("--sglang-dtype", default="bfloat16")
    parser.add_argument("--sglang-tp", "--sglang-tensor-parallel-size", dest="sglang_tp", type=int, default=1)
    parser.add_argument("--sglang-kv-cache-dtype", default=None, help="Optional e.g. fp8")
    parser.add_argument("--sglang-max-running-requests", type=int, default=128)
    parser.add_argument("--sglang-disable-cudnn-check", dest="sglang_disable_cudnn_check", action="store_true", default=True, help="Disable CuDNN compatibility check in sglang")
    parser.add_argument("--sglang-enable-cudnn-check", dest="sglang_disable_cudnn_check", action="store_false", help="Keep CuDNN compatibility check enabled")
    parser.add_argument("--sglang-no-trust-remote-code", dest="sglang_trust_remote_code", action="store_false", default=True)
    parser.add_argument(
        "--sglang-extra-arg",
        action="append",
        default=[],
        help="Extra raw args to pass to sglang.launch_server (repeatable)",
    )
    parser.add_argument("--ego", action="append", default=None, help="Filter ego name, repeatable")
    parser.add_argument("--day", action="append", default=None, help="Filter day, e.g. DAY4, repeatable")
    parser.add_argument("--max-events", type=int, default=None, help="Limit total processed events")
    parser.add_argument("--no-audio", action="store_true", help="Skip audio extraction")
    parser.add_argument("--workers", type=int, default=4, help="Parallel request workers")
    parser.add_argument(
        "--vllm-safe-media-uuid",
        dest="vllm_safe_media_uuid",
        action="store_true",
        default=True,
        help="Attach unique media UUIDs so vLLM does not reuse multimodal cache entries across requests",
    )
    parser.add_argument(
        "--no-vllm-safe-media-uuid",
        dest="vllm_safe_media_uuid",
        action="store_false",
        help="Do not attach vLLM media UUIDs; use this only for servers that reject extra content-part fields",
    )
    parser.add_argument("--sglang-ready-timeout", type=int, default=120, help="Seconds to wait for local sglang server readiness")
    parser.add_argument("--keep-sglang-server", action="store_true", help="Do not stop local sglang server when done")
    parser.add_argument("--resume", action="store_true", default=True, help="Skip events already present in --output")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite --output and regenerate all events")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    api_url_explicit = args.api_url is not None
    if args.launch_sglang and not api_url_explicit:
        args.api_url = _sglang_api_url(args.sglang_host, args.sglang_port)
    if not args.api_url:
        raise ValueError("api-url is required when --no-sglang-launch and AEM_OMNI_API_URL is unset")

    sglang_python = args.sglang_python or sys.executable
    if args.launch_sglang:
        if not os.path.isabs(sglang_python):
            resolved = shutil.which(sglang_python)
            if resolved:
                sglang_python = resolved
        if not os.path.exists(sglang_python) or not os.access(sglang_python, os.X_OK):
            logging.warning(
                "sglang executable is not valid (%s). Falling back to external API mode.",
                sglang_python,
            )
            args.launch_sglang = False
        elif not _has_sglang_launch_server(sglang_python):
            logging.warning(
                "sglang launch server not available in interpreter %s. Falling back to external API mode.",
                sglang_python,
            )
            args.launch_sglang = False

    if not args.launch_sglang and not api_url_explicit:
        args.api_url = DEFAULT_OMNI_API_URL

    if args.launch_sglang and not args.sglang_model_path:
        raise ValueError(
            "sglang launch is enabled, but --sglang-model-path is empty. "
            "Set --sglang-model-path or AEM_OMNI_MODEL_PATH."
        )

    setup_logger(args.verbose)
    logging.info("Start: split_root=%s", args.split_root)
    logging.info("Start: transcript_root=%s", args.transcript_root)
    logging.info("Start: api_url=%s", args.api_url)
    logging.info(
        "Start: launch_sglang=%s trust_remote_code=%s model_path=%s",
        _bool_str(args.launch_sglang),
        _bool_str(args.sglang_trust_remote_code),
        args.sglang_model_path,
    )
    logging.info("Start: disable_cudnn_check=%s", _bool_str(args.sglang_disable_cudnn_check))
    logging.info("Start: sglang_python=%s", sglang_python)
    logging.info("Start: port=%s tp=%s dtype=%s", args.sglang_port, args.sglang_tp, args.sglang_dtype)
    logging.info("Start: workers=%s", args.workers)

    sglang_proc: Optional[subprocess.Popen] = None
    sglang_log = None
    omni_output_log = os.path.join(
        os.path.dirname(args.output),
        "omni_model_output.jsonl",
    )
    sglang_log_path = os.path.join(
        os.path.dirname(args.output),
        "sglang_server.log",
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    try:
        if args.launch_sglang:
            logging.info("Launching local sglang service ...")
            sglang_proc, sglang_log = _launch_sglang_server(
                python_path=sglang_python,
                model_path=args.sglang_model_path,
                host=args.sglang_host,
                port=args.sglang_port,
                dtype=args.sglang_dtype,
                tensor_parallel_size=args.sglang_tp,
                disable_cudnn_check=args.sglang_disable_cudnn_check,
                kv_cache_dtype=args.sglang_kv_cache_dtype,
                max_running_requests=args.sglang_max_running_requests,
                trust_remote_code=args.sglang_trust_remote_code,
                extra_sglang_args=args.sglang_extra_arg,
                log_path=sglang_log_path,
            )

            logging.info("Waiting for sglang server to become ready...")
            if not _wait_for_sglang_server(
                _sglang_api_url(args.sglang_host, args.sglang_port),
                timeout_sec=args.sglang_ready_timeout,
            ):
                raise RuntimeError("sglang server did not become ready in time.")

            if not args.api_url.startswith(f"http://{args.sglang_host}:{args.sglang_port}/v1/chat/completions"):
                logging.warning(
                    "launch_sglang enabled but api_url is overridden (%s), using provided endpoint.",
                    args.api_url,
                )

        completed_keys = load_completed_event_keys(args.output) if args.resume else set()
        if completed_keys:
            logging.info("Resume enabled: loaded %s completed events from %s", len(completed_keys), args.output)

        tasks: List[EventTask] = []
        total_skipped = 0
        for event in iter_event_records(args.split_root, args.ego, args.day):
            task = build_event_task(event, args.transcript_root, args.frame_root, args.no_audio)
            if task is None:
                continue
            if args.resume and event_key_from_task(task) in completed_keys:
                total_skipped += 1
                continue
            if args.max_events is not None and len(tasks) >= args.max_events:
                break
            tasks.append(task)
        if not tasks:
            logging.info("No valid pending events found. skipped_completed=%s", total_skipped)
            return
        logging.info("Prepared pending tasks=%s skipped_completed=%s", len(tasks), total_skipped)

        total_processed = 0
        total_failed = 0
        output_mode = "a" if args.resume else "w"
        with open(args.output, output_mode, encoding="utf-8") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                future_map = {}
                for idx, task in enumerate(tasks):
                    worker_id = idx % max(1, args.workers)
                    future = ex.submit(
                        run_one_task,
                        task,
                        args.api_url,
                        args.model_name,
                        omni_output_log,
                        worker_id,
                        0,
                        args.vllm_safe_media_uuid,
                    )
                    future_map[future] = task

                for future in concurrent.futures.as_completed(future_map):
                    task = future_map[future]
                    res = future.result()
                    if not isinstance(res, dict):
                        total_failed += 1
                        logging.warning("Invalid result type for %s", task.event_video_path)
                        continue
                    if res.get("ok"):
                        out_f.write(json.dumps(res["event"], ensure_ascii=False) + "\n")
                        out_f.flush()
                        total_processed += 1
                        logging.info(
                            "Done event=%s | caption=%s | prediction=%s | qa=%s",
                            task.event_time_label,
                            _preview_text(res["event"].get("caption", "")),
                            _preview_text(res["event"].get("prediction", "")),
                            _preview_text(res["event"].get("qa", "")),
                        )
                    else:
                        total_failed += 1
                        logging.warning("Event failed: %s, err=%s", task.event_video_path, res.get("error"))

        logging.info(
            "Completed. total_processed=%s total_failed=%s skipped_completed=%s output=%s",
            total_processed,
            total_failed,
            total_skipped,
            args.output,
        )
    finally:
        if args.launch_sglang:
            _shutdown_sglang_server(sglang_proc, sglang_log, keep=args.keep_sglang_server)


if __name__ == "__main__":
    run()
