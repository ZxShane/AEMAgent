#!/usr/bin/env python3
"""
Retrieval-augmented EgoLife/Ego-R1 QA evaluation.

For each question, this script retrieves:
  1. top-k caption memories,
  2. top-k similar QA memories,
  3. top-k semantic graph nodes from pkl,
then attaches one frame for each retrieved caption and asks a vision-language
model to answer the multiple-choice question.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import pickle
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except Exception:  # pragma: no cover - handled at runtime
    Image = None


EVAL_ROOT = Path(os.environ.get("AEM_DATA_ROOT", Path(__file__).resolve().parent / "data"))
EGAGENT_ROOT = EVAL_ROOT / "EGAgentForApi" / "egagent"
DEFAULT_QA_ROOTS = {
    "egolife": EVAL_ROOT / "EgoLife",
    "egor1": EVAL_ROOT / "Ego-R1",
}
DEFAULT_CAPTION_ROOTS = [
    EGAGENT_ROOT / "captions" / "fused_dt_and_qwen3-vlcaptions",
    EGAGENT_ROOT / "captions" / "qwen3-vl_captions",
]
DEFAULT_IMAGE_ROOT = EGAGENT_ROOT / "image_1fps"
DEFAULT_SEMANTIC_ROOT = Path(__file__).resolve().parent / "output" / "reflect_from_omni_parallel"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "retrieval_qa_eval.jsonl"
DEFAULT_EPISODIC_MEMORY = Path(__file__).resolve().parent / "output" / "episodic_memory.jsonl"
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL") or os.environ.get("AEM_LLM_API_URL") or "http://127.0.0.1:8004/v1"
DEFAULT_MODEL = os.environ.get("AEM_LLM_MODEL") or os.environ.get("AEM_LLM_MODEL_FALLBACK") or "qwen3-vl-30b"
DEFAULT_EMBEDDING_MODEL = Path(os.environ.get("AEM_EMBEDDING_MODEL", Path(__file__).resolve().parent / "models" / "embedding-model"))
DEFAULT_EMBEDDING_QUERY_INSTRUCTION = "Retrieve video memories that are useful for answering the multiple-choice question."
NO_THINKING_INSTRUCTION = (
    "Do not output hidden reasoning or thinking process. Do not include <think> tags. "
    "Return only the requested strict JSON object."
)


SUBJECT_TO_EGO = {
    "A1_JAKE": "Jake",
    "A2_ALICE": "Alice",
    "A3_TASHA": "Tasha",
    "A4_LUCIA": "Lucia",
    "A5_KATRINA": "Katrina",
    "A6_SHURE": "Shure",
}
EGO_TO_SUBJECT = {v.lower(): k for k, v in SUBJECT_TO_EGO.items()}


@dataclass
class MemoryItem:
    text: str
    day: str | None = None
    timestamp: str | None = None
    source: str | None = None
    meta: dict[str, Any] | None = None


@dataclass
class ScoredItem:
    score: float
    item: MemoryItem


class BM25Index:
    def __init__(self, items: list[MemoryItem]) -> None:
        self.items = items
        self.docs = [tokenize(item.text) for item in items]
        self.doc_len = [len(doc) for doc in self.docs]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(set(doc))

    def score_all(self, query: str) -> list[tuple[int, float]]:
        if not self.items:
            return []
        q_terms = tokenize(query)
        if not q_terms:
            return []

        n_docs = len(self.docs)
        q_counts = Counter(q_terms)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[int, float]] = []

        for idx, doc in enumerate(self.docs):
            tf = Counter(doc)
            score = 0.0
            for term, qf in q_counts.items():
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * self.doc_len[idx] / (self.avgdl or 1.0))
                score += idf * (freq * (k1 + 1.0) / denom) * (1.0 + 0.1 * min(qf - 1, 3))
            if score > 0:
                scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def search(self, query: str, top_k: int) -> list[ScoredItem]:
        if top_k <= 0:
            return []
        return [ScoredItem(score=score, item=self.items[idx]) for idx, score in self.score_all(query)[:top_k]]


class TfidfIndex:
    def __init__(self, items: list[MemoryItem]) -> None:
        self.items = items
        self.docs = [tokenize(item.text) for item in items]
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(set(doc))

        n_docs = len(self.docs)
        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in self.df.items()
        }
        self.doc_vectors = [self._vectorize_counts(Counter(doc)) for doc in self.docs]

    def _vectorize_counts(self, counts: Counter[str]) -> dict[str, float]:
        weighted: dict[str, float] = {}
        norm_sq = 0.0
        for term, count in counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            weight = (1.0 + math.log(count)) * idf
            weighted[term] = weight
            norm_sq += weight * weight
        if norm_sq <= 0:
            return {}
        norm = math.sqrt(norm_sq)
        return {term: weight / norm for term, weight in weighted.items()}

    def search(self, query: str, top_k: int) -> list[ScoredItem]:
        if not self.items or top_k <= 0:
            return []
        q_vec = self._vectorize_counts(Counter(tokenize(query)))
        if not q_vec:
            return []

        scored: list[ScoredItem] = []
        q_terms = set(q_vec)
        for idx, doc_vec in enumerate(self.doc_vectors):
            score = sum(q_vec[term] * doc_vec.get(term, 0.0) for term in q_terms)
            if score > 0:
                scored.append(ScoredItem(score=score, item=self.items[idx]))

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


class RandomIndex:
    def __init__(self, items: list[MemoryItem], *, seed: int = 0, namespace: str = "memories") -> None:
        self.items = items
        self.seed = seed
        self.namespace = namespace

    def search(self, query: str, top_k: int) -> list[ScoredItem]:
        if not self.items or top_k <= 0:
            return []
        k = min(top_k, len(self.items))
        digest = hashlib.sha256()
        digest.update(f"random-index-v1\nseed={self.seed}\nnamespace={self.namespace}\n".encode("utf-8"))
        digest.update((query or "").encode("utf-8"))
        rng = random.Random(int.from_bytes(digest.digest()[:8], "big"))
        indices = rng.sample(range(len(self.items)), k)
        return [ScoredItem(score=1.0 - rank / max(k, 1), item=self.items[idx]) for rank, idx in enumerate(indices)]


class DenseIndex:
    _MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any, Any]] = {}

    def __init__(
        self,
        items: list[MemoryItem],
        model_name_or_path: str | Path,
        *,
        device: str = "auto",
        device_map: str = "none",
        batch_size: int = 16,
        cache_dir: Path | None = None,
        cache_name: str = "memories",
        max_length: int = 512,
        query_instruction: str = DEFAULT_EMBEDDING_QUERY_INSTRUCTION,
    ) -> None:
        self.items = items
        self.model_name_or_path = str(model_name_or_path)
        self.device = self._resolve_device(device)
        self.device_map = device_map.strip().lower()
        self.input_device = self.device
        self.batch_size = max(1, batch_size)
        self.max_length = max_length
        self.query_instruction = query_instruction.strip()
        self.embeddings = self._load_or_encode(cache_dir, cache_name)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _cache_path(self, cache_dir: Path | None, cache_name: str) -> Path | None:
        if cache_dir is None:
            return None
        digest = hashlib.sha256()
        digest.update(b"dense-index-v2-lasttoken\n")
        digest.update(self.model_name_or_path.encode("utf-8"))
        digest.update(f"\nmax_length={self.max_length}\n".encode("utf-8"))
        for item in self.items:
            digest.update((item.text or "").encode("utf-8"))
            digest.update(b"\0")
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cache_name).strip("_") or "memories"
        return cache_dir / f"{safe_name}.{digest.hexdigest()[:16]}.npz"

    def _load_or_encode(self, cache_dir: Path | None, cache_name: str) -> Any:
        try:
            import numpy as np
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("Dense retrieval requires numpy to be installed.") from exc

        if not self.items:
            return np.zeros((0, 0), dtype="float32")

        cache_path = self._cache_path(cache_dir, cache_name)
        if cache_path and cache_path.exists():
            data = np.load(cache_path)
            return data["embeddings"].astype("float32")

        embeddings = self._encode_texts([item.text for item in self.items]).astype("float32")
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
            with tmp_path.open("wb") as f:
                np.savez_compressed(f, embeddings=embeddings)
            os.replace(tmp_path, cache_path)
        return embeddings

    def _model(self) -> tuple[Any, Any, Any]:
        cache_key = (self.model_name_or_path, self.device, self.device_map)
        cached = self._MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("Dense retrieval requires torch and transformers to be installed.") from exc

        tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs: dict[str, Any] = {"trust_remote_code": True, "dtype": "auto"}
        if self.device_map not in {"", "none"}:
            model_kwargs["device_map"] = self.device_map
        model = AutoModel.from_pretrained(self.model_name_or_path, **model_kwargs)
        if self.device_map in {"", "none"}:
            model.to(self.device)
        self.input_device = str(next(model.parameters()).device)
        model.eval()
        self._MODEL_CACHE[cache_key] = (tokenizer, model, torch)
        return self._MODEL_CACHE[cache_key]

    def _encode_texts(self, texts: list[str]) -> Any:
        import numpy as np

        tokenizer, model, torch = self._model()
        vectors = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.input_device) for key, value in encoded.items()}
                output = model(**encoded)
                hidden = output.last_hidden_state
                last_token_indices = encoded["attention_mask"].sum(dim=1).clamp(min=1) - 1
                pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_token_indices]
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(pooled.detach().cpu().float().numpy())
        return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, 0), dtype="float32")

    def _format_query(self, query: str) -> str:
        if not self.query_instruction:
            return query
        return f"Instruct: {self.query_instruction}\nQuery: {query}"

    def score_all(self, query: str) -> list[tuple[int, float]]:
        if not self.items:
            return []
        query_vec = self._encode_texts([self._format_query(query)])[0]
        scores = self.embeddings @ query_vec
        ranked = scores.argsort()[::-1]
        return [(int(idx), float(scores[idx])) for idx in ranked if scores[idx] > 0]

    def search(self, query: str, top_k: int) -> list[ScoredItem]:
        if top_k <= 0:
            return []
        return [ScoredItem(score=score, item=self.items[idx]) for idx, score in self.score_all(query)[:top_k]]


class HybridIndex:
    def __init__(
        self,
        items: list[MemoryItem],
        model_name_or_path: str | Path,
        *,
        alpha: float = 0.5,
        device: str = "auto",
        device_map: str = "none",
        batch_size: int = 16,
        cache_dir: Path | None = None,
        cache_name: str = "memories",
        max_length: int = 512,
        query_instruction: str = DEFAULT_EMBEDDING_QUERY_INSTRUCTION,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"hybrid alpha must be in [0, 1], got {alpha}")
        self.items = items
        self.alpha = alpha
        self.bm25 = BM25Index(items)
        self.dense = DenseIndex(
            items,
            model_name_or_path,
            device=device,
            device_map=device_map,
            batch_size=batch_size,
            cache_dir=cache_dir,
            cache_name=cache_name,
            max_length=max_length,
            query_instruction=query_instruction,
        )

    @staticmethod
    def _minmax(scores: list[tuple[int, float]]) -> dict[int, float]:
        if not scores:
            return {}
        values = [score for _, score in scores]
        min_score = min(values)
        max_score = max(values)
        if max_score <= min_score:
            return {idx: 1.0 for idx, _ in scores}
        span = max_score - min_score
        return {idx: (score - min_score) / span for idx, score in scores}

    def search(self, query: str, top_k: int) -> list[ScoredItem]:
        if not self.items or top_k <= 0:
            return []
        bm25_scores = self._minmax(self.bm25.score_all(query))
        dense_scores = self._minmax(self.dense.score_all(query))
        candidate_ids = set(bm25_scores) | set(dense_scores)
        scored = [
            ScoredItem(
                score=self.alpha * bm25_scores.get(idx, 0.0) + (1.0 - self.alpha) * dense_scores.get(idx, 0.0),
                item=self.items[idx],
            )
            for idx in candidate_ids
        ]
        scored = [hit for hit in scored if hit.score > 0]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["egolife", "egor1"], default="egor1")
    parser.add_argument("--subject", required=True, help="EgoLife subject id, e.g. A1_JAKE or A6_SHURE.")
    parser.add_argument("--qa-json", type=Path, help="Override QA JSON path.")
    parser.add_argument(
        "--episodic-memory",
        type=Path,
        nargs="*",
        default=[DEFAULT_EPISODIC_MEMORY],
        help="AEMAgent-generated episodic-memory JSONL files or directories.",
    )
    parser.add_argument(
        "--caption-roots",
        type=Path,
        nargs="*",
        default=[],
        help="Optional legacy caption directories; not used in the paper setting.",
    )
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--semantic-root", type=Path, default=DEFAULT_SEMANTIC_ROOT)
    parser.add_argument("--semantic-pkl", type=Path, help="Override semantic graph pickle path.")
    parser.add_argument(
        "--semantic-log-fallback",
        action="store_true",
        help="If semantic pkl cannot be loaded, parse run_reflect*.log instead. Disabled by default so evaluation really uses pkl.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY") or "EMPTY")
    parser.add_argument("--retriever", choices=["bm25", "tfidf", "dense", "hybrid", "random"], default="dense")
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Seed for deterministic random retrieval sampling.",
    )
    parser.add_argument(
        "--hybrid-alpha",
        type=float,
        default=0.5,
        help="BM25 weight for hybrid retrieval: score = alpha * normalized_bm25 + (1 - alpha) * normalized_dense.",
    )
    parser.add_argument("--embedding-model", type=Path, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-device", default="auto", help="Device for dense retrieval embeddings, e.g. auto, cuda, cuda:0, cpu.")
    parser.add_argument(
        "--embedding-device-map",
        default="none",
        help="Transformers device_map for dense retrieval, e.g. none or auto. Use auto with CUDA_VISIBLE_DEVICES=0,1 to shard on two GPUs.",
    )
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--embedding-max-length", type=int, default=512)
    parser.add_argument("--embedding-query-instruction", default=DEFAULT_EMBEDDING_QUERY_INSTRUCTION)
    parser.add_argument(
        "--embedding-cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "embedding_cache",
        help="Directory for cached dense memory embeddings.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--semantic-top-k", type=int, default=5, help="Number of semantic graph nodes to retrieve.")
    parser.add_argument(
        "--semantic-node-neighbors",
        type=int,
        default=12,
        help="Maximum incident semantic edges included as context for each retrieved pkl node.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Retrieve only; do not call the model.")
    parser.add_argument(
        "--use-benchmark-qa-as-memory",
        action="store_true",
        help="Legacy diagnostic only. The paper setting uses generated episodic QA and leaves this disabled.",
    )
    parser.add_argument("--hide-retrieved-qa-answer", action="store_true", help="Only applies with --use-benchmark-qa-as-memory.")
    parser.add_argument(
        "--memory-components",
        nargs="+",
        choices=["visual", "caption", "qa", "semantic"],
        default=["visual", "caption", "qa", "semantic"],
        help=(
            "Memory components exposed to the model. visual attaches frames selected by caption retrieval; "
            "caption exposes retrieved caption text; qa exposes similar QA memories; semantic exposes semantic graph nodes."
        ),
    )
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-backoff", type=float, default=5.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--repeat-id", type=int, default=1, help="Repeat index recorded in each result row.")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--no-images", action="store_true", help="Use text-only retrieved memories; do not attach frames.")
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", (text or "").lower())


def normalize_base_url(base_url: str) -> str:
    base_url = (base_url or "").strip().rstrip("/")
    if base_url.endswith("/chat/completions"):
        base_url = base_url[: -len("/chat/completions")]
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    return base_url


def ego_from_subject(subject: str) -> str:
    return SUBJECT_TO_EGO.get(subject.upper(), subject.split("_", 1)[-1].title())


def subject_slug(subject: str, ego: str) -> str:
    return f"egolife-{ego.lower()}"


def question_text(row: dict[str, Any]) -> str:
    parts = [
        str(row.get("trigger") or ""),
        str(row.get("question") or ""),
        str(row.get("keywords") or ""),
        str(row.get("type") or ""),
    ]
    for key in ["choice_a", "choice_b", "choice_c", "choice_d"]:
        if row.get(key):
            parts.append(str(row[key]))
    return "\n".join(p for p in parts if p)


def format_question(row: dict[str, Any]) -> str:
    choices = []
    for letter in "abcd":
        key = f"choice_{letter}"
        if key in row:
            choices.append(f"{letter.upper()}. {row[key]}")
    return (
        f"Question ID: {row.get('ID')}\n"
        f"Type: {row.get('type')}\n"
        f"Trigger: {row.get('trigger')}\n"
        f"Question: {row.get('question')}\n"
        + "\n".join(choices)
    )


def load_qa(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"QA file must be a list: {path}")
    return data


def caption_key_to_time(key: str) -> tuple[str | None, str | None]:
    stem = Path(key).stem
    m = re.search(r"(DAY\d+).*?(\d{6,})$", stem, flags=re.IGNORECASE)
    if not m:
        return None, None
    return m.group(1).upper(), m.group(2)


def load_caption_memories(caption_roots: list[Path], subject: str, ego: str) -> list[MemoryItem]:
    items: list[MemoryItem] = []
    seen: set[tuple[str | None, str | None, str]] = set()
    slug = subject_slug(subject, ego)
    for root in caption_roots:
        cap_dir = root / slug
        if not cap_dir.exists():
            continue
        for path in sorted(cap_dir.glob("*.json")):
            try:
                records = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"Warning: failed to read caption file {path}: {exc}", file=sys.stderr)
                continue
            if not isinstance(records, list):
                continue
            for obj in records:
                if not isinstance(obj, dict):
                    continue
                for key, value in obj.items():
                    day, ts = caption_key_to_time(key)
                    text = str(value or "").strip()
                    dedupe = (day, ts, text)
                    if not text or dedupe in seen:
                        continue
                    seen.add(dedupe)
                    items.append(
                        MemoryItem(
                            text=text,
                            day=day,
                            timestamp=ts,
                            source=str(path),
                            meta={"clip": key},
                        )
                    )
    return items


def memory_value_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        preferred = [
            "overall caption",
            "overall_caption",
            "caption",
            "text",
            "content",
            "predicted_event",
        ]
        parts = [memory_value_to_text(value.get(key)) for key in preferred if key in value]
        parts = [part for part in parts if part]
        return "\n".join(parts) if parts else json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "\n".join(part for part in (memory_value_to_text(item) for item in value) if part)
    return str(value)


def iter_episodic_paths(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.jsonl")))
    return files


def extract_generated_qa(payload: Any) -> list[dict[str, str]]:
    if isinstance(payload, dict):
        payload = (
            payload.get("curiosity_qna")
            or payload.get("qa")
            or payload.get("qna")
            or payload.get("question_answer_pairs")
            or []
        )
    if not isinstance(payload, list):
        return []
    pairs = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or item.get("q") or "").strip()
        answer = str(item.get("answer") or item.get("a") or "").strip()
        if question and answer:
            pairs.append({"question": question, "answer": answer})
    return pairs


def load_episodic_memories(
    paths: list[Path], subject: str, ego: str
) -> tuple[list[MemoryItem], list[MemoryItem]]:
    """Load captions and self-generated QA produced by AEMAgent itself."""
    captions: list[MemoryItem] = []
    qa_items: list[MemoryItem] = []
    accepted_ego = ego.casefold()
    accepted_subject = subject.casefold()
    for path in iter_episodic_paths(paths):
        with path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    print(f"Warning: malformed episodic row {path}:{line_no}", file=sys.stderr)
                    continue
                if not isinstance(event, dict):
                    continue
                event_ego = str(event.get("ego_name") or event.get("ego") or "").strip()
                event_subject = str(event.get("subject") or "").strip()
                if event_ego and event_ego.casefold() != accepted_ego:
                    continue
                if event_subject and event_subject.casefold() not in {accepted_subject, accepted_ego}:
                    continue

                day = str(event.get("day") or event.get("current_day") or "").strip() or None
                timestamp = str(
                    event.get("event_time_label")
                    or event.get("timestamp")
                    or event.get("start_time_absolute")
                    or ""
                ).strip() or None
                frame_path = str(
                    event.get("representative_frame_path")
                    or event.get("image_filepath")
                    or ""
                ).strip() or None
                base_meta = {
                    "event_id": event.get("event_id"),
                    "frame_path": frame_path,
                    "event_video_path": event.get("event_video_path"),
                    "source_file": str(path),
                    "source_line": line_no,
                }

                caption_text = memory_value_to_text(
                    event.get("caption") or event.get("fact_caption") or event.get("fact")
                )
                if caption_text:
                    captions.append(
                        MemoryItem(
                            text=caption_text,
                            day=day,
                            timestamp=timestamp,
                            source=str(path),
                            meta=dict(base_meta),
                        )
                    )

                for qa_index, pair in enumerate(extract_generated_qa(event.get("qa")), start=1):
                    qa_items.append(
                        MemoryItem(
                            text=f"Question: {pair['question']}\nAnswer: {pair['answer']}",
                            day=day,
                            timestamp=timestamp,
                            source=str(path),
                            meta={**base_meta, "qa_index": qa_index},
                        )
                    )
    return captions, qa_items


def load_qa_memories(rows: list[dict[str, Any]], hide_answer: bool) -> list[MemoryItem]:
    items = []
    for row in rows:
        answer = "" if hide_answer else f"\nAnswer: {row.get('answer')}\nReason: {row.get('reason') or ''}"
        text = f"{format_question(row)}{answer}"
        target = row.get("target_time") or {}
        items.append(
            MemoryItem(
                text=text,
                day=str(target.get("date") or "") or None,
                timestamp=str(target.get("time") or "") or None,
                source="qa",
                meta={"ID": str(row.get("ID"))},
            )
        )
    return items


def find_semantic_pkl(root: Path, ego: str, override: Path | None) -> Path | None:
    if override:
        return override if override.exists() else None
    candidates = sorted(root.glob(f"*/semantic_{ego}.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    direct = root / ego / f"semantic_{ego}.pkl"
    if direct.exists():
        candidates.insert(0, direct)
    return candidates[0] if candidates else None


def edge_to_text(u: Any, v: Any, data: dict[str, Any]) -> str:
    relation = data.get("relation") or data.get("rel_type") or "related_to"
    timestamp = str(data.get("timestamp") or "")
    status = data.get("status") or ""
    text = f"[{u}] --({relation})--> [{v}]"
    if timestamp:
        text += f" (Time: {timestamp})"
    if status:
        text += f" (Status: {status})"
    return text


def load_semantic_node_memories(
    path: Path | None,
    neighbor_limit: int,
    allow_log_fallback: bool = False,
) -> list[MemoryItem]:
    if not path or not path.exists():
        return []
    try:
        with path.open("rb") as f:
            graph = pickle.load(f)
    except Exception as exc:
        if allow_log_fallback:
            print(f"Warning: failed to load semantic graph {path}: {exc}", file=sys.stderr)
            return load_semantic_memories_from_logs(path.parent)
        raise RuntimeError(
            "Failed to load semantic pkl. The pkl stores a networkx graph, so run this "
            "script with a Python environment that has networkx installed, for example:\n"
            "  python "
            "videoagent_eval/VideoAgent/eval_retrieval_qa.py ...\n"
            f"Original error for {path}: {exc}"
        ) from exc

    items: list[MemoryItem] = []
    for node, attrs in graph.nodes(data=True):
        incident_edges: list[tuple[str, str | None, str | None]] = []
        for u, v, data in graph.out_edges(node, data=True):
            timestamp = str(data.get("timestamp") or "")
            day, ts = timestamp_to_day_time(timestamp)
            incident_edges.append((edge_to_text(u, v, data), day, ts))
        for u, v, data in graph.in_edges(node, data=True):
            timestamp = str(data.get("timestamp") or "")
            day, ts = timestamp_to_day_time(timestamp)
            incident_edges.append((edge_to_text(u, v, data), day, ts))

        incident_edges.sort(key=lambda x: x[0])
        selected_edges = incident_edges[: max(0, neighbor_limit)]
        attr_text = ", ".join(f"{k}={v}" for k, v in attrs.items() if k != "appearance_encoding")
        text_parts = [f"Semantic node: [{node}]"]
        if attr_text:
            text_parts.append(f"Node attributes: {attr_text}")
        if selected_edges:
            text_parts.append("Incident semantic memories:\n" + "\n".join(edge for edge, _, _ in selected_edges))

        day = selected_edges[0][1] if selected_edges else None
        ts = selected_edges[0][2] if selected_edges else None
        items.append(
            MemoryItem(
                text="\n".join(text_parts),
                day=day,
                timestamp=ts,
                source=str(path),
                meta={
                    "node": str(node),
                    "degree": graph.degree(node),
                    "node_type": attrs.get("type"),
                    "neighbor_edges": len(incident_edges),
                },
            )
        )
    return items


def timestamp_to_day_time(timestamp: str) -> tuple[str | None, str | None]:
    m = re.search(r"(DAY\d+)\s*-\s*(\d+)", timestamp or "", flags=re.IGNORECASE)
    if not m:
        return None, None
    return m.group(1).upper(), m.group(2)


def load_semantic_memories_from_logs(directory: Path) -> list[MemoryItem]:
    items: list[MemoryItem] = []
    if not directory.exists():
        return items
    patterns = [
        re.compile(
            r"(?:New Knowledge Learned|Memory Reinforcement).*?\((?:at|updated to)\s+([^)]+)\):\s*(\[[^\n]+)",
            flags=re.IGNORECASE,
        ),
        re.compile(r"Consolidated:\s*(\[[^\n]+)", flags=re.IGNORECASE),
    ]
    for log_path in sorted(directory.glob("run_reflect*.log")):
        try:
            lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            timestamp = ""
            text = ""
            m = patterns[0].search(line)
            if m:
                timestamp = m.group(1)
                text = m.group(2)
            else:
                m = patterns[1].search(line)
                if m:
                    text = m.group(1)
                    timestamp = "Consolidated"
            if not text:
                continue
            day = None
            ts = None
            tm = re.search(r"(DAY\d+)\s*-\s*(\d+)", timestamp, flags=re.IGNORECASE)
            if tm:
                day, ts = tm.group(1).upper(), tm.group(2)
            if timestamp:
                text = f"{text} (Time: {timestamp})"
            items.append(MemoryItem(text=text, day=day, timestamp=ts, source=str(log_path), meta={"fallback": "log"}))
    return items


def nearest_frame_path(image_root: Path, subject: str, day: str | None, timestamp: str | None) -> Path | None:
    if not day or not timestamp:
        return None
    day_dir = image_root / f"image_1fps_{subject.upper()}" / day.upper()
    if not day_dir.exists():
        return None
    target = int(re.sub(r"\D", "", timestamp) or "0")
    best_path = None
    best_delta = None
    for path in day_dir.glob("*.jpg"):
        try:
            ts = int(path.stem)
        except ValueError:
            continue
        delta = abs(ts - target)
        if best_delta is None or delta < best_delta:
            best_path = path
            best_delta = delta
    return best_path


def image_to_data_url(path: Path, max_side: int, jpeg_quality: int) -> str:
    if Image is None:
        raw = path.read_bytes()
    else:
        with Image.open(path) as img:
            img = img.convert("RGB")
            width, height = img.size
            long_side = max(width, height)
            if max_side and long_side > max_side:
                scale = max_side / long_side
                img = img.resize((max(1, int(width * scale)), max(1, int(height * scale))))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            raw = buf.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def build_prompt(
    row: dict[str, Any],
    captions: list[ScoredItem],
    qa_items: list[ScoredItem],
    semantics: list[ScoredItem],
    frame_paths: list[Path],
) -> str:
    cap_lines = []
    for idx, scored in enumerate(captions, start=1):
        item = scored.item
        cap_lines.append(
            f"[Caption {idx}] day={item.day} timestamp={item.timestamp} score={scored.score:.3f}\n"
            f"clip={item.meta.get('clip') if item.meta else ''}\n{item.text}"
        )

    qa_lines = []
    for idx, scored in enumerate(qa_items, start=1):
        item = scored.item
        qa_lines.append(f"[QA {idx}] score={scored.score:.3f}\n{item.text}")

    semantic_lines = []
    for idx, scored in enumerate(semantics, start=1):
        node = scored.item.meta.get("node") if scored.item.meta else None
        degree = scored.item.meta.get("degree") if scored.item.meta else None
        semantic_lines.append(f"[Semantic Node {idx}] node={node} degree={degree} score={scored.score:.3f}\n{scored.item.text}")

    frame_lines = [f"[Frame {i}] {path}" for i, path in enumerate(frame_paths, start=1)]

    available = []
    if frame_lines:
        available.append("attached frames")
    if cap_lines:
        available.append("retrieved captions")
    if qa_lines:
        available.append("similar QA memories")
    if semantic_lines:
        available.append("semantic graph memories")
    evidence_desc = ", ".join(available) if available else "the current question only"

    return (
        "You are answering an egocentric memory multiple-choice question.\n"
        f"Use only the available evidence: {evidence_desc}.\n"
        "Return strict JSON only: {\"mcq_prediction\":\"A|B|C|D\", \"justification\":\"...\"}.\n\n"
        "Current question:\n"
        f"{format_question(row)}\n\n"
        "Retrieved caption memories:\n"
        f"{chr(10).join(cap_lines) if cap_lines else 'None'}\n\n"
        "Retrieved similar QA memories:\n"
        f"{chr(10).join(qa_lines) if qa_lines else 'None'}\n\n"
        "Retrieved semantic graph nodes from pkl:\n"
        f"{chr(10).join(semantic_lines) if semantic_lines else 'None'}\n\n"
        "Attached frames, in caption rank order:\n"
        f"{chr(10).join(frame_lines) if frame_lines else 'None'}"
    )


def call_chat_completion(
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    image_paths: list[Path],
    timeout: float,
    max_retries: int,
    retry_backoff: float,
    max_tokens: int,
    temperature: float,
    disable_thinking: bool,
    max_side: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    url = normalize_base_url(base_url) + "/chat/completions"
    if disable_thinking:
        prompt = f"{NO_THINKING_INSTRUCTION}\n\n{prompt}"
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for path in image_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(path, max_side=max_side, jpeg_quality=jpeg_quality)},
            }
        )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    data = json.dumps(payload).encode("utf-8")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            time.sleep(retry_backoff * attempt)
    raise RuntimeError(f"chat completion failed after {max_retries} attempts: {last_exc}")


def parse_prediction(response_text: str) -> tuple[str | None, str]:
    text = (response_text or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        obj = json.loads(text)
        pred = str(obj.get("mcq_prediction") or obj.get("answer") or "").strip().upper()
        just = str(obj.get("justification") or obj.get("reason") or "")
    except Exception:
        m = re.search(r"\b([ABCD])\b", text.upper())
        pred = m.group(1) if m else ""
        just = text
    return (pred if pred in {"A", "B", "C", "D"} else None), just


def already_done_ids(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            done.add(str(obj.get("ID")))
    return done


def build_memory_index(items: list[MemoryItem], args: argparse.Namespace, cache_name: str) -> Any:
    if args.retriever == "bm25":
        return BM25Index(items)
    if args.retriever == "tfidf":
        return TfidfIndex(items)
    if args.retriever == "random":
        return RandomIndex(items, seed=args.random_seed, namespace=cache_name)
    if args.retriever == "dense":
        return DenseIndex(
            items,
            args.embedding_model,
            device=args.embedding_device,
            device_map=args.embedding_device_map,
            batch_size=args.embedding_batch_size,
            cache_dir=args.embedding_cache_dir,
            cache_name=cache_name,
            max_length=args.embedding_max_length,
            query_instruction=args.embedding_query_instruction,
        )
    if args.retriever == "hybrid":
        return HybridIndex(
            items,
            args.embedding_model,
            alpha=args.hybrid_alpha,
            device=args.embedding_device,
            device_map=args.embedding_device_map,
            batch_size=args.embedding_batch_size,
            cache_dir=args.embedding_cache_dir,
            cache_name=cache_name,
            max_length=args.embedding_max_length,
            query_instruction=args.embedding_query_instruction,
        )
    raise ValueError(f"Unsupported retriever: {args.retriever}")


def main() -> None:
    args = parse_args()
    memory_components = set(args.memory_components)
    subject = args.subject.upper()
    ego = ego_from_subject(subject)
    qa_path = args.qa_json or (DEFAULT_QA_ROOTS[args.dataset] / f"{subject}.json")
    rows = load_qa(qa_path)
    rows = rows[args.start :]
    if args.limit:
        rows = rows[: args.limit]

    needs_caption_index = bool({"visual", "caption"} & memory_components)
    episodic_captions, generated_qa = load_episodic_memories(
        args.episodic_memory, subject, ego
    )
    caption_items = episodic_captions if needs_caption_index else []
    if needs_caption_index and args.caption_roots:
        caption_items.extend(load_caption_memories(args.caption_roots, subject, ego))
    qa_items = generated_qa if "qa" in memory_components else []
    if "qa" in memory_components and args.use_benchmark_qa_as_memory:
        print(
            "Warning: benchmark QA is being used as retrieval memory. This is a legacy diagnostic "
            "and is not the paper setting.",
            file=sys.stderr,
        )
        qa_items.extend(
            load_qa_memories(load_qa(qa_path), hide_answer=args.hide_retrieved_qa_answer)
        )
    semantic_pkl = find_semantic_pkl(args.semantic_root, ego, args.semantic_pkl) if "semantic" in memory_components else None
    semantic_items = (
        load_semantic_node_memories(
            semantic_pkl,
            neighbor_limit=args.semantic_node_neighbors,
            allow_log_fallback=args.semantic_log_fallback,
        )
        if "semantic" in memory_components
        else []
    )

    caption_index = build_memory_index(caption_items, args, f"{subject}_{args.dataset}_captions") if needs_caption_index else None
    qa_index = build_memory_index(qa_items, args, f"{subject}_{args.dataset}_qa") if "qa" in memory_components else None
    semantic_index = build_memory_index(semantic_items, args, f"{subject}_{args.dataset}_semantic") if "semantic" in memory_components else None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done_ids = already_done_ids(args.output) if args.resume else set()

    print(f"Subject={subject} ego={ego} dataset={args.dataset}")
    print(f"QA={qa_path} rows={len(rows)}")
    print(f"Memory components={','.join(sorted(memory_components))}")
    print(
        f"Caption memories={len(caption_items)} generated QA memories={len(generated_qa)} "
        f"semantic nodes={len(semantic_items)} semantic_pkl={semantic_pkl}"
    )
    if ({"caption", "visual"} & memory_components) and not caption_items:
        raise RuntimeError("No AEMAgent episodic captions were loaded. Check --episodic-memory.")
    if "qa" in memory_components and not qa_items:
        raise RuntimeError("No self-generated episodic QA memories were loaded. Check --episodic-memory.")
    print(f"Retriever={args.retriever}")
    if args.retriever in {"dense", "hybrid"}:
        print(
            "Embedding model="
            f"{args.embedding_model} device={args.embedding_device} device_map={args.embedding_device_map} "
            f"batch_size={args.embedding_batch_size} "
            f"max_length={args.embedding_max_length} cache_dir={args.embedding_cache_dir}"
        )
    if args.retriever == "hybrid":
        print(f"Hybrid alpha={args.hybrid_alpha}")
    print(f"Output={args.output}")

    correct = 0
    total = 0
    mode = "a" if args.resume else "w"
    with args.output.open(mode, encoding="utf-8") as out_f:
        for row in rows:
            qid = str(row.get("ID"))
            if qid in done_ids:
                continue
            query = question_text(row)

            retrieval_start = time.perf_counter()
            retrieval_timing = {
                "caption_search_s": None,
                "qa_search_s": None,
                "semantic_search_s": None,
            }

            caption_hits_for_frames = []
            if caption_index is not None:
                start = time.perf_counter()
                caption_hits_for_frames = caption_index.search(query, args.top_k)
                retrieval_timing["caption_search_s"] = time.perf_counter() - start

            captions = caption_hits_for_frames if "caption" in memory_components else []
            qa_hits = []
            if qa_index is not None:
                start = time.perf_counter()
                qa_hits = [hit for hit in qa_index.search(query, args.top_k + 5) if str(hit.item.meta.get("ID")) != qid]
                qa_hits = qa_hits[: args.top_k]
                retrieval_timing["qa_search_s"] = time.perf_counter() - start
            semantics = []
            if semantic_index is not None:
                start = time.perf_counter()
                semantics = semantic_index.search(query, args.semantic_top_k)
                retrieval_timing["semantic_search_s"] = time.perf_counter() - start
            retrieval_time_s = time.perf_counter() - retrieval_start

            frame_paths = []
            if "visual" in memory_components and not args.no_images:
                for hit in caption_hits_for_frames[: args.top_k]:
                    recorded_path = (hit.item.meta or {}).get("frame_path")
                    frame_path = Path(recorded_path) if recorded_path else None
                    if not frame_path or not frame_path.exists():
                        frame_path = nearest_frame_path(args.image_root, subject, hit.item.day, hit.item.timestamp)
                    if frame_path and frame_path.exists():
                        frame_paths.append(frame_path)

            prompt = build_prompt(row, captions, qa_hits, semantics, frame_paths)
            raw_response = None
            pred = None
            justification = ""
            error = None
            inference_time_s = 0.0

            if not args.dry_run:
                try:
                    inference_start = time.perf_counter()
                    response = call_chat_completion(
                        base_url=args.base_url,
                        model=args.model,
                        api_key=args.api_key,
                        prompt=prompt,
                        image_paths=frame_paths,
                        timeout=args.request_timeout,
                        max_retries=args.max_retries,
                        retry_backoff=args.retry_backoff,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        disable_thinking=args.disable_thinking,
                        max_side=args.max_side,
                        jpeg_quality=args.jpeg_quality,
                    )
                    raw_response = response
                    content = response["choices"][0]["message"]["content"]
                    pred, justification = parse_prediction(content)
                except Exception as exc:
                    error = str(exc)
                finally:
                    inference_time_s = time.perf_counter() - inference_start
            else:
                justification = "dry-run"

            answer = str(row.get("answer") or "").strip().upper()
            is_correct = (pred == answer) if pred else False
            total += 1
            correct += int(is_correct)

            result = {
                "ID": row.get("ID"),
                "dataset": args.dataset,
                "subject": subject,
                "ego": ego,
                "question": row.get("question"),
                "type": row.get("type"),
                "answer": answer,
                "mcq_prediction": pred,
                "correct": is_correct if pred else None,
                "justification": justification,
                "error": error,
                "retrieval_time_s": retrieval_time_s,
                "inference_time_s": inference_time_s,
                "total_time_s": retrieval_time_s + inference_time_s,
                "retrieval_timing": retrieval_timing,
                "retrieved_captions": [
                    {
                        "score": h.score,
                        "day": h.item.day,
                        "timestamp": h.item.timestamp,
                        "text": h.item.text,
                        "meta": h.item.meta,
                    }
                    for h in captions
                ],
                "retrieved_qa": [
                    {"score": h.score, "text": h.item.text, "meta": h.item.meta} for h in qa_hits
                ],
                "retrieved_semantic_nodes": [
                    {
                        "score": h.score,
                        "day": h.item.day,
                        "timestamp": h.item.timestamp,
                        "text": h.item.text,
                        "meta": h.item.meta,
                    }
                    for h in semantics
                ],
                "frame_paths": [str(p) for p in frame_paths],
                "memory_components": sorted(memory_components),
                "retriever": args.retriever,
                "top_k": args.top_k,
                "semantic_top_k": args.semantic_top_k,
                "model": args.model,
                "repeat_id": args.repeat_id,
                "raw_response": raw_response,
            }
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_f.flush()

            acc = (correct / total * 100.0) if total else 0.0
            print(f"ID={qid} pred={pred} ans={answer} correct={is_correct} running_acc={correct}/{total}={acc:.2f}%")


if __name__ == "__main__":
    main()
