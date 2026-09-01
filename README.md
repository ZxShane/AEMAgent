# AEMAgent

Official implementation of **AEMAgent: Cognition-Inspired Active Memory Formation for Very-Long Video Understanding**.

AEMAgent replaces fixed-window passive recording with an active memory pipeline that decides:

1. **when to remember** with surprise-guided event selection;
2. **how to explore** with multimodal captions, self-generated QA, and short-horizon prediction;
3. **when to reflect** through prediction-error-driven semantic updates;
4. **how to consolidate** event knowledge into compact long-term semantic memory.

The repository contains the complete AEMAgent memory-construction and evaluation path for EgoLifeQA and Ego-R1 Bench. Dataset files and model weights are not redistributed. No dataset samples, annotations, archives, or download scripts are included.

## Method-to-code map

| Paper component | Implementation |
| --- | --- |
| End-to-end agent orchestration | `aemagent.py` |
| Surprise-Guided Event Selection | `agent_base/dino.py`, `run_dino_split_jsonl.py` |
| Audio-aware boundary gate | `estimate_speech_prob` and `decide_accept` in `run_dino_split_jsonl.py` |
| Exploratory Episodic Memory Encoding | `agent_base/omni.py`, `run_omni_from_dino_events.py` |
| Visual memory | midpoint representative frames written by `run_omni_from_dino_events.py` |
| Predictive-Coding-Guided Reflection | `agent_base/llm.py`, `run_reflect_from_omni_results.py` |
| Semantic Memory Consolidation | `SemanticGraphAgent.daily_deep_reflection` |
| Retrieval-Augmented QA | `eval_retrieval_qa.py` |
| Mean@5 and task-wise metrics | `summarize_results.py` |
| Main, retrieval, and memory ablations | `scripts/run_paper_eval.py`, `configs/` |
| Memory-token accounting | `measure_memory.py` |

## Environment

Python 3.10 or newer is required.

```bash
git clone https://github.com/ZxShane/AEMAgent.git
cd AEMAgent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set model paths and OpenAI-compatible endpoints in `.env`, then load it with `source .env`. API keys are read only from `OPENAI_API_KEY`; no credentials are stored in the repository.

The paper uses:

- DINOv3 for streaming visual surprise;
- Qwen3-Omni-30B-A3B for event captioning, self-generated QA, and prediction;
- Qwen3-VL for prediction-error judgment, reflection, grounding, and consolidation;
- Qwen3-Embedding-4B for dense retrieval;
- Qwen3.5-35B-A3B, Qwen3-VL-30B, Mistral-Small-3.1-24B, and Gemma-3-27B as response models.

## Data layout

Obtain EgoLife, EgoLifeQA, and Ego-R1 Bench from their official releases and arrange videos and transcripts as follows:

```text
data/
├── videos/
│   ├── A1_JAKE/DAY1/*.mp4
│   ├── A2_ALICE/DAY1/*.mp4
│   └── ...
├── transcripts/
│   ├── A1_JAKE/DAY1/*.srt
│   └── ...
├── EgoLifeQA/A1_JAKE.json
└── Ego-R1/A1_JAKE.json
```

The six public benchmark subject identifiers are configured in the code: `A1_JAKE`, `A2_ALICE`, `A3_TASHA`, `A4_LUCIA`, `A5_KATRINA`, and `A6_SHURE`. Paper evaluation uses `A1_JAKE` for EgoLifeQA and all six subjects for Ego-R1.

## Build AEMAgent memory

### 1. Select salient events

The paper settings are the defaults: EMA update rate `0.1`, visual threshold `0.1`, relative peak threshold `2.5`, and minimum event duration `3.0` seconds.

```bash
python3 run_dino_split_jsonl.py \
  --dataset-root /path/to/data/videos \
  --output-root output/events
```

The command is resumable. Use `--max-events 10` for a smoke run.

### 2. Generate episodic and visual memory

```bash
python3 run_omni_from_dino_events.py \
  --split-root output/events \
  --transcript-root /path/to/data/transcripts \
  --output output/episodic_memory.jsonl \
  --frame-root output/visual_memory \
  --api-url http://127.0.0.1:8010/v1/chat/completions \
  --model-name Qwen3-Omni-30B-A3B \
  --workers 4
```

Each event produces a factual audiovisual caption, 3-5 self-generated QA pairs, a 1-5 second prediction, and a temporally aligned representative frame.

### 3. Build and consolidate semantic memory

```bash
python3 run_reflect_from_omni_results.py \
  --input output/episodic_memory.jsonl \
  --output-dir output/semantic_memory \
  --api-url http://127.0.0.1:8004/v1/chat/completions \
  --model Qwen3-VL-30B-Instruct \
  --daily-reflection \
  --resume
```

Semantic updates are triggered by prediction errors, grounded against the current factual caption, and consolidated at the end of each day.

## Evaluate

The default paper setting uses dense retrieval with `K=5` for episodic and semantic memory. The evaluator reads **AEMAgent-generated QA memory** from `episodic_memory.jsonl`; benchmark answers are never used as memory unless the explicitly marked legacy diagnostic flag is enabled.

```bash
python3 eval_retrieval_qa.py \
  --dataset egor1 \
  --subject A1_JAKE \
  --qa-json /path/to/data/Ego-R1/A1_JAKE.json \
  --episodic-memory output/episodic_memory.jsonl \
  --semantic-root output/semantic_memory \
  --image-root output/visual_memory \
  --embedding-model /path/to/Qwen3-Embedding-4B \
  --base-url http://127.0.0.1:8001/v1 \
  --model Qwen3-VL-30B-Instruct \
  --retriever dense \
  --top-k 5 \
  --semantic-top-k 5 \
  --repeat-id 1 \
  --output results/qwen3vl/egor1/A1_JAKE.repeat1.jsonl
```

Run `--dry-run --limit 10` first to validate memory paths without calling the response model.

### Paper experiment matrices

Copy a manifest and replace the paths and service endpoints:

```bash
cp configs/paper_eval.example.json configs/paper_eval.json
python3 scripts/run_paper_eval.py --config configs/paper_eval.json --dry-run
python3 scripts/run_paper_eval.py --config configs/paper_eval.json
```

Available manifests:

- `configs/paper_eval.example.json`: four response models, two benchmarks, five repeats;
- `configs/retrieval.example.json`: Random, BM25, TF-IDF, Dense, and Hybrid retrieval;
- `configs/ablation.example.json`: E, S, V, E+S, V+E, V+S, VES without QA, and full VES.
- `configs/topk.example.json`: retrieval depths 3, 5, 7, 10, and 15.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the canonical
paper settings, evaluation coverage, and the documented differences from a
small number of archived development runs.

Summarize all subjects and repeats:

```bash
python3 summarize_results.py results/ \
  --json-output results/summary.json \
  --csv-output results/summary.csv
```

Measure textual memory cost with the same tokenizer across methods:

```bash
python3 measure_memory.py \
  --subject A1_JAKE \
  --episodic-memory output/episodic_memory.jsonl \
  --semantic-root output/semantic_memory \
  --tokenizer /path/to/response-model-tokenizer
```

## Tests

```bash
pip install -e '.[dev]'
pytest
python3 -m compileall -q .
```

The tests cover AEMAgent episodic-memory loading, strict answer parsing, and the treatment of missing predictions as incorrect during aggregation.

## Citation

```bibtex
@inproceedings{zhao2026aemagent,
  title     = {AEMAgent: Cognition-Inspired Active Memory Formation for Very-Long Video Understanding},
  author    = {Zhao, Xian and Zhang, Jiaming and Chu, Haonan and Bo, Weihao and Chen, Xu and Qiu, Delai and Zhang, Yi and Liu, Shengping and Yu, Jian and Sang, Jitao},
  year      = {2026}
}
```

## License

Released under the Apache License 2.0. See [`LICENSE`](LICENSE).

## Notes on reproducibility

- Full benchmark reproduction requires the official datasets and the model weights listed above.
- OpenAI-compatible endpoints may be served by vLLM, SGLang, or another implementation that supports the required image, video, and audio content parts.
- The repository does not include precomputed memories or paper-result outputs; it provides the code and manifests needed to regenerate them.
- Generated JSONL memories, semantic-graph checkpoints, evaluation tables, media, logs, datasets, and model weights are excluded by `.gitignore` and must remain local.
