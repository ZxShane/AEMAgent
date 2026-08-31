#!/usr/bin/env python3
"""Launch the evaluation runs declared in a JSON experiment manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output_root = Path(config["output_root"])
    repeats = int(config.get("repeats", 5))
    common = [str(value) for value in config.get("common_args", [])]

    for run in config["runs"]:
        components = run.get("memory_components", ["visual", "caption", "qa", "semantic"])
        for dataset in run.get("datasets", ["egolife", "egor1"]):
            dataset_subjects = run.get("dataset_subjects", config.get("dataset_subjects", {}))
            subjects = dataset_subjects.get(dataset, run.get("subjects", config.get("subjects", [])))
            if not subjects:
                raise ValueError(f"No subjects configured for dataset {dataset!r} in run {run['name']!r}")
            for subject in subjects:
                qa_path = Path(config["qa_roots"][dataset]) / f"{subject}.json"
                for repeat_id in range(1, repeats + 1):
                    label = run["name"]
                    output = output_root / label / dataset / f"{subject}.repeat{repeat_id}.jsonl"
                    command = [
                        sys.executable,
                        str(ROOT / "eval_retrieval_qa.py"),
                        "--dataset", dataset,
                        "--subject", subject,
                        "--qa-json", str(qa_path),
                        "--episodic-memory", str(config["episodic_memory"]),
                        "--semantic-root", str(config["semantic_root"]),
                        "--image-root", str(config["image_root"]),
                        "--embedding-model", str(config["embedding_model"]),
                        "--base-url", str(run["base_url"]),
                        "--model", str(run["model"]),
                        "--retriever", str(run.get("retriever", "dense")),
                        "--top-k", str(run.get("top_k", 5)),
                        "--semantic-top-k", str(run.get("semantic_top_k", run.get("top_k", 5))),
                        "--repeat-id", str(repeat_id),
                        "--output", str(output),
                        "--memory-components", *components,
                        *common,
                        *[str(value) for value in run.get("extra_args", [])],
                    ]
                    print(" ".join(command), flush=True)
                    if not args.dry_run:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
