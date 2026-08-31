#!/usr/bin/env python3
"""Aggregate AEMAgent JSONL predictions into paper-style Mean@N metrics."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="Result JSONL files or directories")
    parser.add_argument("--json-output", type=Path, help="Optional summary JSON path")
    parser.add_argument("--csv-output", type=Path, help="Optional summary CSV path")
    return parser.parse_args()


def result_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.jsonl")))
    return files


def iter_rows(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in result_files(paths):
        with path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSONL row {path}:{line_no}: {exc}") from exc
                if isinstance(row, dict) and "ID" in row:
                    yield row


def safe_mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def group_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("dataset"),
        row.get("model"),
        row.get("retriever"),
        "+".join(row.get("memory_components") or []),
        row.get("top_k"),
        row.get("semantic_top_k"),
    )


def summarize(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[group_key(row)][int(row.get("repeat_id") or 1)].append(row)

    summaries = []
    for key, repeat_rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        repeat_metrics = []
        task_by_repeat: dict[str, list[float]] = defaultdict(list)
        for repeat_id, items in sorted(repeat_rows.items()):
            total = len(items)
            correct = sum(1 for item in items if item.get("correct") is True)
            task_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in items:
                task_groups[str(item.get("type") or item.get("task_type") or "unknown")].append(item)
            task_accuracy = {}
            for task, task_items in task_groups.items():
                value = sum(1 for item in task_items if item.get("correct") is True) / len(task_items) * 100.0
                task_accuracy[task] = value
                task_by_repeat[task].append(value)
            repeat_metrics.append(
                {
                    "repeat_id": repeat_id,
                    "samples": total,
                    "accuracy": (correct / total * 100.0) if total else 0.0,
                    "retrieval_time_s": safe_mean([float(item.get("retrieval_time_s") or 0.0) for item in items]),
                    "inference_time_s": safe_mean([float(item.get("inference_time_s") or 0.0) for item in items]),
                    "total_time_s": safe_mean([float(item.get("total_time_s") or 0.0) for item in items]),
                    "task_accuracy": task_accuracy,
                }
            )

        dataset, model, retriever, components, top_k, semantic_top_k = key
        summaries.append(
            {
                "dataset": dataset,
                "model": model,
                "retriever": retriever,
                "memory_components": components,
                "top_k": top_k,
                "semantic_top_k": semantic_top_k,
                "repeats": len(repeat_metrics),
                "mean_accuracy": safe_mean([metric["accuracy"] for metric in repeat_metrics]),
                "mean_retrieval_time_s": safe_mean([metric["retrieval_time_s"] for metric in repeat_metrics]),
                "mean_inference_time_s": safe_mean([metric["inference_time_s"] for metric in repeat_metrics]),
                "mean_total_time_s": safe_mean([metric["total_time_s"] for metric in repeat_metrics]),
                "task_mean_accuracy": {
                    task: safe_mean(values) for task, values in sorted(task_by_repeat.items())
                },
                "repeat_metrics": repeat_metrics,
            }
        )
    return summaries


def write_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "model", "retriever", "memory_components", "top_k", "semantic_top_k",
        "repeats", "mean_accuracy", "mean_retrieval_time_s", "mean_inference_time_s", "mean_total_time_s",
        "task_mean_accuracy",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            row = {field: summary.get(field) for field in fields}
            row["task_mean_accuracy"] = json.dumps(row["task_mean_accuracy"], ensure_ascii=False, sort_keys=True)
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    summaries = summarize(iter_rows(args.inputs))
    rendered = json.dumps(summaries, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")
    if args.csv_output:
        write_csv(args.csv_output, summaries)


if __name__ == "__main__":
    main()
