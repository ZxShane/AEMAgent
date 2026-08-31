import argparse
import json
import logging
import os
import re
import time
from typing import List, Optional

import librosa
import numpy as np
from moviepy import VideoFileClip

from project_temp import configure_project_temp, project_temp_path

from agent_base.dino import MoviePyStreamingDetector


logging.getLogger("moviepy").setLevel(logging.ERROR)

configure_project_temp()

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.environ.get("AEM_DATASET_ROOT", os.path.join(CURRENT_DIR, "data", "videos"))
DINO_MODEL_PATH = os.environ.get("AEM_DINO_MODEL_PATH", os.path.join(CURRENT_DIR, "models", "dinov3"))
OUTPUT_ROOT = os.environ.get("AEM_EVENT_ROOT", os.path.join(CURRENT_DIR, "output", "events"))
CHECKPOINT_BASENAME = ".dino_split_checkpoint.json"

EGO_PERSONS = [
    {"folder": "A1_JAKE", "ego_name": "Jake"},
    {"folder": "A2_ALICE", "ego_name": "Alice"},
    {"folder": "A3_TASHA", "ego_name": "Tasha"},
    {"folder": "A4_LUCIA", "ego_name": "Lucia"},
    {"folder": "A5_KATRINA", "ego_name": "Katrina"},
    {"folder": "A6_SHURE", "ego_name": "Shure"},
]

VISUAL_THRESHOLD = 0.1
PEAK_RATIO = 2.5
MIN_EVENT_DURATION = 3.0
AUDIT_AUDIO_WINDOW_SECONDS = 6.0
AUDIO_TAIL_SILENCE_SECONDS = 1.5
AUDIO_BLOCK_THRESHOLD = 0.65
AUDIO_PASS_THRESHOLD = 0.30
AUDIO_SILENCE_CONFIRM_THRESHOLD = 0.50


class StopAfterMaxEvents(RuntimeError):
    pass


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def default_checkpoint_path(output_root: str) -> str:
    return os.path.join(output_root, CHECKPOINT_BASENAME)


def load_checkpoint(path: str, dataset_root: str, output_root: str) -> dict:
    if not os.path.exists(path):
        return {
            "version": 1,
            "dataset_root": dataset_root,
            "output_root": output_root,
            "total_events": 0,
            "days": {},
        }

    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as e:
        logging.warning("[DINO] failed to load checkpoint: %s", e)
        return {
            "version": 1,
            "dataset_root": dataset_root,
            "output_root": output_root,
            "total_events": 0,
            "days": {},
        }

    if not isinstance(payload, dict):
        payload = {}

    if payload.get("dataset_root") != dataset_root or payload.get("output_root") != output_root:
        return {
            "version": 1,
            "dataset_root": dataset_root,
            "output_root": output_root,
            "total_events": 0,
            "days": {},
        }

    return {
        "version": int(payload.get("version", 1)),
        "dataset_root": payload.get("dataset_root", dataset_root),
        "output_root": payload.get("output_root", output_root),
        "total_events": int(payload.get("total_events", 0)),
        "days": payload.get("days", {}),
    }


def save_checkpoint(path: str, payload: dict) -> None:
    ensure_dir(os.path.dirname(path))
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def extract_base_timestamp(video_path: str) -> Optional[float]:
    match = re.search(r"(\d{8})(?:\.\w+)?$", os.path.basename(video_path))
    if not match:
        return None
    time_str = match.group(1)
    h = int(time_str[0:2])
    m = int(time_str[2:4])
    s = int(time_str[4:6])
    f = int(time_str[6:8])
    return h * 3600 + m * 60 + s + f / 100.0


def write_jsonl(path: str, record: dict) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def recover_day_state_from_outputs(
    output_jsonl: str,
    clips_dir: str,
    total_chunks: int,
) -> Optional[dict]:
    if not os.path.exists(output_jsonl):
        return None

    event_count = 0
    last_record = None
    try:
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    logging.warning("[DINO] invalid jsonl line in %s, ignoring existing output recovery", output_jsonl)
                    return None
                event_count += 1
                last_record = record
    except OSError as e:
        logging.warning("[DINO] failed to inspect existing output %s: %s", output_jsonl, e)
        return None

    if event_count == 0 or last_record is None:
        return None

    if not os.path.isdir(clips_dir):
        return None

    recovered_event_counter = last_record.get("event_id", event_count)
    try:
        recovered_event_counter = int(recovered_event_counter)
    except (TypeError, ValueError):
        recovered_event_counter = event_count

    try:
        recovered_last_event_time = float(last_record.get("end_time_relative", 0.0))
    except (TypeError, ValueError):
        recovered_last_event_time = 0.0

    return {
        "status": "complete",
        "next_chunk_index": total_chunks,
        "next_chunk_offset": recovered_last_event_time,
        "event_counter": recovered_event_counter,
        "last_event_time": recovered_last_event_time,
        "recovered_from_existing_output": True,
    }


def format_mm_time(detector: MoviePyStreamingDetector, abs_seconds: float) -> str:
    return detector.format_hhmmssff(abs_seconds)


def estimate_speech_prob(video_path: Optional[str], tail_seconds: float = AUDIT_AUDIO_WINDOW_SECONDS) -> tuple[float, float]:
    if not video_path or not os.path.exists(video_path):
        return 0.0, 1.0

    clip = None
    temp_audio_path = None
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            return 0.0, 1.0

        if tail_seconds > 0 and getattr(clip, "duration", 0.0):
            clip_duration = float(clip.duration or 0.0)
            if clip_duration > tail_seconds:
                start = max(0.0, clip_duration - tail_seconds)
                if hasattr(clip, "subclipped"):
                    clip = clip.subclipped(start, clip_duration)
                else:
                    clip = clip.subclip(start, clip_duration)

        temp_audio_path = project_temp_path(prefix="dino-audio-", suffix=".wav")
        clip.audio.write_audiofile(temp_audio_path, logger=None)

        y, sr = librosa.load(temp_audio_path, sr=None, mono=True)
        if y.size == 0:
            return 0.0, 1.0

        frame_length = max(int(0.03 * sr), 256)
        hop_length = max(int(0.015 * sr), 128)
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        if rms.size == 0:
            return 0.0, 1.0

        noise_floor = float(np.percentile(rms, 20))
        speech_peak = float(np.percentile(rms, 90))
        spread = max(speech_peak - noise_floor, 1e-8)
        norm = np.clip((rms - noise_floor) / spread, 0.0, 1.0)

        nonsilent_segments = librosa.effects.split(
            y,
            top_db=30,
            frame_length=frame_length,
            hop_length=hop_length,
        )
        voiced_samples = sum(end - start for start, end in nonsilent_segments)
        voiced_ratio = float(voiced_samples / max(len(y), 1))

        tail_frame_count = max(1, int(AUDIO_TAIL_SILENCE_SECONDS * sr / hop_length))
        tail_rms = rms[-tail_frame_count:] if rms.size >= tail_frame_count else rms
        quiet_threshold = noise_floor + 0.20 * spread
        trailing_silence_ratio = float(np.mean(tail_rms <= quiet_threshold)) if tail_rms.size else 1.0

        energy_score = float(np.clip(norm.mean(), 0.0, 1.0))
        peak_score = float(np.clip(np.percentile(norm, 85), 0.0, 1.0))
        speech_prob = 0.5 * voiced_ratio + 0.3 * energy_score + 0.2 * peak_score
        return float(np.clip(speech_prob, 0.0, 1.0)), float(np.clip(trailing_silence_ratio, 0.0, 1.0))
    except Exception as e:
        print(f"[DINO] speech_prob estimation failed for {video_path}: {e}")
        return 0.0, 1.0
    finally:
        if clip is not None:
            try:
                clip.close()
            except Exception:
                pass
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
            except Exception:
                pass


def decide_accept(event_duration: float, speech_prob: float, trailing_silence_ratio: float) -> tuple[bool, str]:
    del event_duration
    if speech_prob >= AUDIO_BLOCK_THRESHOLD and trailing_silence_ratio < AUDIO_SILENCE_CONFIRM_THRESHOLD:
        return False, "audio_blocked"
    if speech_prob <= AUDIO_PASS_THRESHOLD:
        return True, "audio_passed"
    if trailing_silence_ratio >= AUDIO_SILENCE_CONFIRM_THRESHOLD:
        return True, "audio_passed"
    return True, "audio_ambiguous"


def process_day(
    video_stream: List[str],
    ego_name: str,
    current_day: str,
    output_jsonl: str,
    clips_dir: str,
    max_events: Optional[int] = None,
    start_chunk_index: int = 0,
    start_event_counter: int = 0,
    start_last_event_time: float = 0.0,
    start_chunk_offset: float = 0.0,
    day_base_timestamp: Optional[float] = None,
    on_chunk_done=None,
) -> tuple[int, dict]:
    day_start = time.time()
    detector = MoviePyStreamingDetector(
        model_path=DINO_MODEL_PATH,
        threshold=VISUAL_THRESHOLD,
        peak_ratio=PEAK_RATIO,
        max_llm_frames=16,
        save_dir=clips_dir,
    )
    print(f"[DINO] Detector ready for {ego_name} {current_day} in {time.time() - day_start:.2f}s. Resume chunk={start_chunk_index}, base_offset={start_chunk_offset:.2f}s, events={start_event_counter}")
    detector.min_event_duration = MIN_EVENT_DURATION
    detector.rejection_cooldown = max(1.0, detector.min_event_duration * 0.5)
    detector.event_counter = start_event_counter
    detector.last_event_time = start_last_event_time
    detector.global_time_offset = start_chunk_offset
    if day_base_timestamp is not None:
        detector.base_timestamp_seconds = day_base_timestamp

    written_events = 0
    status = "complete"
    next_chunk_index = start_chunk_index
    stopped_index = start_chunk_index

    def on_event(event_video_b64, timestamp):
        nonlocal written_events

        start_rel = detector.last_event_time
        end_rel = timestamp
        event_duration = end_rel - start_rel
        event_path = getattr(detector, "last_event_path", None)
        speech_prob, trailing_silence_ratio = estimate_speech_prob(event_path)
        accepted, audio_verdict = decide_accept(event_duration, speech_prob, trailing_silence_ratio)

        if not accepted:
            print(
                f"[DINO] reject candidate: duration={event_duration:.2f}s speech_prob={speech_prob:.2f} verdict={audio_verdict}"
            )
            return False

        abs_start_sec = detector.base_timestamp_seconds + start_rel
        abs_end_sec = detector.base_timestamp_seconds + end_rel
        event_id = detector.event_counter + 1
        event_video_path = event_path or os.path.join(
            clips_dir,
            f"{detector.current_day}-{detector.current_ego}-event{event_id}-{format_mm_time(detector, abs_start_sec)}-{format_mm_time(detector, abs_end_sec)}.mp4",
        )

        record = {
            "event_id": event_id,
            "ego_name": ego_name,
            "day": current_day,
            "source_video_chunk": os.path.basename(getattr(detector, "current_chunk", "unknown_video")),
            "start_time_relative": round(start_rel, 2),
            "end_time_relative": round(end_rel, 2),
            "duration": round(event_duration, 2),
            "start_time_absolute": format_mm_time(detector, abs_start_sec),
            "end_time_absolute": format_mm_time(detector, abs_end_sec),
            "event_time_label": f"{format_mm_time(detector, abs_start_sec)} to {format_mm_time(detector, abs_end_sec)}",
            "event_video_path": event_video_path,
            "speech_prob": round(speech_prob, 3),
            "trailing_silence_ratio": round(trailing_silence_ratio, 3),
            "audio_verdict": audio_verdict,
            "audio_window_seconds": AUDIT_AUDIO_WINDOW_SECONDS,
        }
        write_jsonl(output_jsonl, record)
        written_events += 1
        print(
            f"[DINO] {ego_name} {current_day} -> event {record['event_id']}: {record['event_time_label']} | speech_prob={speech_prob:.2f}"
        )

        if max_events is not None and written_events >= max_events:
            raise StopAfterMaxEvents(f"Reached max_events={max_events}")

        return True

    if start_chunk_index >= len(video_stream):
        return 0, {
            "status": "complete",
            "next_chunk_index": start_chunk_index,
            "next_chunk_offset": detector.global_time_offset,
            "event_counter": detector.event_counter,
            "last_event_time": detector.last_event_time,
        }

    current_chunk_idx = start_chunk_index - 1
    try:
        for chunk_idx, chunk in enumerate(video_stream[start_chunk_index:], start=start_chunk_index):
            current_chunk_idx = chunk_idx
            detector.current_chunk = chunk
            chunk_start = time.time()
            prev_event_counter = detector.event_counter
            chunk_name = os.path.basename(chunk)
            print(f"[DINO] [Chunk Start] {ego_name} {current_day} chunk={chunk_idx + 1}/{len(video_stream)} file={chunk_name}")
            detector.process_video_chunk(chunk, sample_rate=2, on_event_callback=on_event)
            chunk_elapsed = time.time() - chunk_start
            chunk_events = detector.event_counter - prev_event_counter
            print(f"[DINO] [Chunk Done] {ego_name} {current_day} chunk={chunk_idx + 1}/{len(video_stream)} file={chunk_name} elapsed={chunk_elapsed:.2f}s events+={chunk_events} total_events={detector.event_counter}")
            next_chunk_index = chunk_idx + 1
            if on_chunk_done is not None:
                on_chunk_done(
                    status="in_progress",
                    next_chunk_index=next_chunk_index,
                    next_chunk_offset=detector.global_time_offset,
                    event_counter=detector.event_counter,
                    last_event_time=detector.last_event_time,
                )
        detector.flush_remaining(on_event_callback=on_event)
    except StopAfterMaxEvents:
        print(f"[DINO] Stopped after {written_events} events for {ego_name} {current_day}.")
        status = "interrupted"
        if on_chunk_done is not None:
            on_chunk_done(
                status="interrupted",
                next_chunk_index=current_chunk_idx,
                next_chunk_offset=detector.global_time_offset,
                event_counter=detector.event_counter,
                last_event_time=detector.last_event_time,
            )
        return written_events, {
            "status": status,
            "next_chunk_index": current_chunk_idx,
            "next_chunk_offset": detector.global_time_offset,
            "event_counter": detector.event_counter,
            "last_event_time": detector.last_event_time,
        }

    return written_events, {
        "status": status,
        "next_chunk_index": next_chunk_index,
        "next_chunk_offset": detector.global_time_offset,
        "event_counter": detector.event_counter,
        "last_event_time": detector.last_event_time,
    }


def process_dataset(dataset_root: str, output_root: str, max_events: Optional[int] = None, resume: bool = True) -> None:
    checkpoint_path = default_checkpoint_path(output_root)
    if resume:
        checkpoint = load_checkpoint(checkpoint_path, dataset_root, output_root)
    else:
        checkpoint = {
            "version": 1,
            "dataset_root": dataset_root,
            "output_root": output_root,
            "total_events": 0,
            "days": {},
        }

    total_events = int(checkpoint.get("total_events", 0))

    ensure_dir(output_root)

    print(f"[DINO] Dataset root: {dataset_root}")
    print(f"[DINO] Output root: {output_root}")
    print(f"[DINO] Checkpoint: {checkpoint_path}")
    print(f"[DINO] Resume enabled: {resume}")

    for person in EGO_PERSONS:
        folder_name = person["folder"]
        ego_name = person["ego_name"]
        person_dir = os.path.join(dataset_root, folder_name)

        if not os.path.exists(person_dir):
            print(f"[DINO] Missing directory: {person_dir}, skipping.")
            continue

        day_folders = sorted(
            [
                d
                for d in os.listdir(person_dir)
                if os.path.isdir(os.path.join(person_dir, d)) and d.startswith("DAY")
            ]
        )
        if not day_folders:
            continue

        for current_day in day_folders:
            if max_events is not None and total_events >= max_events:
                print(f"[DINO] Global max_events={max_events} reached, stopping dataset traversal.")
                save_checkpoint(checkpoint_path, checkpoint)
                return

            day_dir = os.path.join(person_dir, current_day)
            video_stream = sorted(
                [os.path.join(day_dir, f) for f in os.listdir(day_dir) if f.endswith(".mp4")]
            )
            if not video_stream:
                continue

            day_key = f"{folder_name}/{current_day}"
            day_state = checkpoint.get("days", {}).get(day_key, {})
            day_state.setdefault("person_folder", folder_name)
            day_state.setdefault("ego_name", ego_name)
            day_state.setdefault("day", current_day)

            day_output_dir = os.path.join(output_root, ego_name, current_day)
            clips_dir = os.path.join(day_output_dir, "clips")
            output_jsonl = os.path.join(day_output_dir, "event_splits.jsonl")
            ensure_dir(day_output_dir)

            if resume and day_state.get("status") != "complete":
                recovered_state = recover_day_state_from_outputs(
                    output_jsonl=output_jsonl,
                    clips_dir=clips_dir,
                    total_chunks=len(video_stream),
                )
                if recovered_state is not None:
                    day_state = {
                        "person_folder": folder_name,
                        "ego_name": ego_name,
                        "day": current_day,
                        "output_jsonl": output_jsonl,
                        "total_chunks": len(video_stream),
                        "clips_dir": clips_dir,
                        **recovered_state,
                    }
                    checkpoint.setdefault("days", {})[day_key] = day_state
                    total_events += max(0, int(day_state.get("event_counter", 0)))
                    checkpoint["total_events"] = total_events
                    save_checkpoint(checkpoint_path, checkpoint)
                    print(f"[DINO] Recovered completed day from existing outputs: {ego_name} {current_day}")

            if day_state.get("status") == "complete" and resume:
                print(f"[DINO] Skipping completed day: {ego_name} {current_day}")
                continue

            if not resume:
                with open(output_jsonl, "w", encoding="utf-8"):
                    pass

            start_chunk_index = int(day_state.get("next_chunk_index", 0)) if resume else 0
            start_event_counter = int(day_state.get("event_counter", 0)) if resume else 0
            start_last_event_time = float(day_state.get("last_event_time", 0.0)) if resume else 0.0
            start_chunk_offset = float(day_state.get("next_chunk_offset", 0.0)) if resume else 0.0
            day_base_timestamp = extract_base_timestamp(video_stream[0]) if video_stream else 0.0

            if resume and day_state and start_chunk_index > 0:
                print(f"[DINO] Resuming {ego_name} {current_day} from chunk {start_chunk_index}/{len(video_stream)}")

            remaining_events = max_events - total_events if max_events is not None else None

            print("\n==================================================")
            print(f"[DINO] Processing Ego: {ego_name} | Day: {current_day}")
            print("==================================================")

            def on_chunk_done(
                status: str,
                next_chunk_index: int,
                next_chunk_offset: float,
                event_counter: int,
                last_event_time: float,
            ) -> None:
                checkpoint.setdefault("days", {})[day_key] = {
                    "person_folder": folder_name,
                    "ego_name": ego_name,
                    "day": current_day,
                    "status": status,
                    "next_chunk_index": next_chunk_index,
                    "next_chunk_offset": next_chunk_offset,
                    "event_counter": event_counter,
                    "last_event_time": last_event_time,
                    "output_jsonl": output_jsonl,
                    "total_chunks": len(video_stream),
                    "clips_dir": clips_dir,
                }
                checkpoint["total_events"] = total_events + max(0, event_counter - start_event_counter)
                save_checkpoint(checkpoint_path, checkpoint)

            written_this_day, progress = process_day(
                video_stream=video_stream,
                ego_name=ego_name,
                current_day=current_day,
                output_jsonl=output_jsonl,
                clips_dir=clips_dir,
                max_events=remaining_events,
                start_chunk_index=start_chunk_index,
                start_event_counter=start_event_counter,
                start_last_event_time=start_last_event_time,
                start_chunk_offset=start_chunk_offset,
                day_base_timestamp=day_base_timestamp,
                on_chunk_done=on_chunk_done,
            )

            total_events += written_this_day
            checkpoint["total_events"] = total_events
            checkpoint.setdefault("days", {})[day_key] = {
                "person_folder": folder_name,
                "ego_name": ego_name,
                "day": current_day,
                "status": "complete" if progress["status"] == "complete" else "incomplete",
                "next_chunk_index": progress["next_chunk_index"],
                "next_chunk_offset": progress["next_chunk_offset"],
                "event_counter": progress["event_counter"],
                "last_event_time": progress["last_event_time"],
                "output_jsonl": output_jsonl,
                "total_chunks": len(video_stream),
                "clips_dir": clips_dir,
            }
            save_checkpoint(checkpoint_path, checkpoint)

            print(f"[DINO] Wrote {written_this_day} events to {output_jsonl}")
            if progress["status"] != "complete":
                print(f"[DINO] Incomplete checkpoint for {ego_name} {current_day}, stop run for resumable retry.")
                return

            if max_events is not None and total_events >= max_events:
                print(f"[DINO] Global max_events={max_events} reached, stopping dataset traversal.")
                return

    print(f"[DINO] Done. Total events written: {total_events}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split EgoLife videos into DINO events and write jsonl metadata."
    )
    parser.add_argument("--dataset-root", default=DATASET_ROOT)
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument(
        "--max-events", type=int, default=None, help="Stop after writing this many events in total."
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore checkpoint and restart output writing from scratch.",
    )
    args = parser.parse_args()

    process_dataset(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        max_events=args.max_events,
        resume=not args.no_resume,
    )
