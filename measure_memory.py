#!/usr/bin/env python3
"""Measure episodic and semantic text-memory token cost with a Hugging Face tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_retrieval_qa import (
    ego_from_subject,
    find_semantic_pkl,
    load_episodic_memories,
    load_semantic_node_memories,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--episodic-memory", type=Path, nargs="+", required=True)
    parser.add_argument("--semantic-root", type=Path, required=True)
    parser.add_argument("--semantic-pkl", type=Path)
    parser.add_argument("--tokenizer", required=True, help="Hugging Face tokenizer name or path")
    parser.add_argument("--semantic-node-neighbors", type=int, default=12)
    return parser.parse_args()


def token_count(tokenizer, texts: list[str]) -> int:
    return sum(len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts)


def main() -> None:
    args = parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for token measurement") from exc

    subject = args.subject.upper()
    ego = ego_from_subject(subject)
    captions, qa_items = load_episodic_memories(args.episodic_memory, subject, ego)
    semantic_path = find_semantic_pkl(args.semantic_root, ego, args.semantic_pkl)
    semantic = load_semantic_node_memories(
        semantic_path, neighbor_limit=args.semantic_node_neighbors
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    caption_tokens = token_count(tokenizer, [item.text for item in captions])
    qa_tokens = token_count(tokenizer, [item.text for item in qa_items])
    semantic_tokens = token_count(tokenizer, [item.text for item in semantic])
    print(
        json.dumps(
            {
                "subject": subject,
                "ego": ego,
                "tokenizer": args.tokenizer,
                "caption_memories": len(captions),
                "qa_memories": len(qa_items),
                "semantic_memories": len(semantic),
                "caption_tokens": caption_tokens,
                "qa_tokens": qa_tokens,
                "episodic_tokens": caption_tokens + qa_tokens,
                "semantic_tokens": semantic_tokens,
                "total_text_memory_tokens": caption_tokens + qa_tokens + semantic_tokens,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
