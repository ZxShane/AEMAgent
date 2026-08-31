#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT_ROOT = os.environ.get("AEM_EVENT_ROOT", os.path.join(CURRENT_DIR, "output", "events"))
DEFAULT_OUTPUT_ROOT = os.environ.get("AEM_MERGED_EVENT_ROOT", os.path.join(CURRENT_DIR, "output", "events_merged"))
DEFAULT_PYTHON = os.environ.get("AEM_PYTHON", "python")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge consecutive short DINO event clips into 5-10 second windows."
    )
    parser.add_argument("--input-root", default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ego", required=True, help="Ego name, e.g. Subject01")
    parser.add_argument("--day", action="append", help="Optional day filter. Can be repeated.")
    parser.add_argument("--short-threshold", type=float, default=2.0)
    parser.add_argument("--min-window", type=float, default=5.0)
    parser.add_argument("--max-window", type=float, default=10.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def get_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        proc = subprocess.run(
            [
                DEFAULT_PYTHON,
                "-c",
                "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())",
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        candidate = proc.stdout.strip()
        if candidate and os.path.exists(candidate):
            return candidate
    except Exception:
        pass
    raise RuntimeError("ffmpeg not found")


def event_path(event: Dict[str, Any], day_dir: Path) -> Optional[Path]:
    raw = str(event.get("event_video_path") or "").strip()
    if raw:
        local = day_dir / "clips" / Path(raw).name
        if local.exists():
            return local
    if raw:
        try:
            candidate = Path(raw)
            if candidate.exists():
                return candidate
        except PermissionError:
            pass
    return None


def duration(event: Dict[str, Any]) -> float:
    if event.get("duration") is not None:
        try:
            return float(event["duration"])
        except Exception:
            pass
    try:
        return (int(event["end_time_absolute"]) - int(event["start_time_absolute"])) / 1000.0
    except Exception:
        return 0.0


def sort_key(event: Dict[str, Any]) -> tuple:
    return (
        int(event.get("start_time_absolute") or 0),
        int(event.get("end_time_absolute") or 0),
        int(event.get("event_id") or 0),
    )


def pack_short_run(
    run: List[Dict[str, Any]],
    min_window: float,
    max_window: float,
) -> List[List[Dict[str, Any]]]:
    groups: List[List[Dict[str, Any]]] = []
    i = 0
    while i < len(run):
        group: List[Dict[str, Any]] = []
        total = 0.0
        while i < len(run):
            d = duration(run[i])
            if group and total >= min_window:
                break
            if group and total + d > max_window and total >= min_window:
                break
            group.append(run[i])
            total += d
            i += 1
        groups.append(group)

    if len(groups) >= 2 and sum(duration(e) for e in groups[-1]) < min_window:
        prev_total = sum(duration(e) for e in groups[-2])
        tail_total = sum(duration(e) for e in groups[-1])
        if prev_total + tail_total <= max_window:
            groups[-2].extend(groups[-1])
            groups.pop()
    return groups


def build_groups(
    events: List[Dict[str, Any]],
    short_threshold: float,
    min_window: float,
    max_window: float,
) -> List[List[Dict[str, Any]]]:
    groups: List[List[Dict[str, Any]]] = []
    short_run: List[Dict[str, Any]] = []

    def flush_short_run() -> None:
        nonlocal short_run
        if not short_run:
            return
        if len(short_run) == 1:
            groups.append(short_run)
        else:
            groups.extend(pack_short_run(short_run, min_window, max_window))
        short_run = []

    for event in sorted(events, key=sort_key):
        if duration(event) < short_threshold:
            short_run.append(event)
        else:
            flush_short_run()
            groups.append([event])
    flush_short_run()
    return groups


def concat_videos(ffmpeg: str, sources: List[Path], target: Path) -> None:
    if len(sources) == 1:
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(os.path.abspath(sources[0]), target)
        return

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        list_path = Path(f.name)
        for source in sources:
            escaped = str(source).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")
    try:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            str(target),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode == 0:
            return
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            str(target),
        ]
        subprocess.run(cmd, check=True)
    finally:
        list_path.unlink(missing_ok=True)


def merged_record(group: List[Dict[str, Any]], event_id: int, target: Path) -> Dict[str, Any]:
    first = group[0]
    last = group[-1]
    start = str(first.get("start_time_absolute"))
    end = str(last.get("end_time_absolute"))
    record = dict(first)
    record.update(
        {
            "event_id": event_id,
            "start_time_absolute": start,
            "end_time_absolute": end,
            "event_time_label": f"{start} to {end}",
            "duration": (int(end) - int(start)) / 1000.0,
            "event_video_path": str(target),
            "merged_from_event_ids": [e.get("event_id") for e in group],
            "merged_from_count": len(group),
            "merged_short_events": len(group) > 1,
        }
    )
    if len(group) > 1:
        record["source_video_chunk"] = ";".join(str(e.get("source_video_chunk") or "") for e in group)
        for key in ("speech_prob", "trailing_silence_ratio"):
            values = [e.get(key) for e in group if isinstance(e.get(key), (int, float))]
            if values:
                record[key] = sum(values) / len(values)
    return record


def process_day(args: argparse.Namespace, ffmpeg: str, day_dir: Path, output_day_dir: Path) -> Dict[str, int]:
    split_file = day_dir / "event_splits.jsonl"
    events = [json.loads(line) for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = build_groups(events, args.short_threshold, args.min_window, args.max_window)

    clips_dir = output_day_dir / "clips"
    if output_day_dir.exists() and args.overwrite and not args.dry_run:
        shutil.rmtree(output_day_dir)
    if not args.dry_run:
        clips_dir.mkdir(parents=True, exist_ok=True)

    merged_records: List[Dict[str, Any]] = []
    merged_groups = 0
    missing = 0
    for idx, group in enumerate(groups, start=1):
        start = str(group[0].get("start_time_absolute"))
        end = str(group[-1].get("end_time_absolute"))
        ego = str(group[0].get("ego_name") or args.ego).upper()
        day = str(group[0].get("day") or day_dir.name)
        target = clips_dir / f"{day}-{ego}-event{idx}-{start}-{end}.mp4"
        sources: List[Path] = []
        for event in group:
            path = event_path(event, day_dir)
            if path is None:
                missing += 1
                break
            sources.append(path)
        if len(sources) != len(group):
            continue
        if not args.dry_run:
            concat_videos(ffmpeg, sources, target)
        merged_records.append(merged_record(group, idx, target))
        if len(group) > 1:
            merged_groups += 1

    if not args.dry_run:
        output_jsonl = output_day_dir / "event_splits.jsonl"
        with output_jsonl.open("w", encoding="utf-8") as f:
            for record in merged_records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "original": len(events),
        "merged": len(merged_records),
        "merged_groups": merged_groups,
        "missing": missing,
    }


def main() -> None:
    args = parse_args()
    ffmpeg = get_ffmpeg()
    ego_dir = Path(args.input_root) / args.ego
    out_ego_dir = Path(args.output_root) / args.ego
    if not ego_dir.exists():
        raise FileNotFoundError(ego_dir)

    day_filter = set(args.day or [])
    totals = {"original": 0, "merged": 0, "merged_groups": 0, "missing": 0}
    for day_dir in sorted(p for p in ego_dir.iterdir() if p.is_dir() and p.name.startswith("DAY")):
        if day_filter and day_dir.name not in day_filter:
            continue
        stats = process_day(args, ffmpeg, day_dir, out_ego_dir / day_dir.name)
        for key, value in stats.items():
            totals[key] += value
        print(
            f"{args.ego} {day_dir.name}: original={stats['original']} merged={stats['merged']} "
            f"merged_groups={stats['merged_groups']} missing={stats['missing']}"
        )
    print(
        f"TOTAL {args.ego}: original={totals['original']} merged={totals['merged']} "
        f"reduced={totals['original'] - totals['merged']} merged_groups={totals['merged_groups']} "
        f"missing={totals['missing']} output={out_ego_dir}"
    )


if __name__ == "__main__":
    main()
