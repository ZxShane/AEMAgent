# Reproducibility protocol

This repository treats the protocol described in the paper as the canonical
configuration. The example manifests intentionally regenerate memories and do
not bundle the authors' generated memories or prediction files.

## Canonical paper configuration

- Event selection: EMA update rate 0.1, visual threshold 0.1, relative peak
  threshold 2.5, minimum duration 3 seconds, and the audio boundary gate.
- Episodic encoding: Qwen3-Omni-30B-A3B, temperature 0.1, maximum 4096 output
  tokens. Captioning, curiosity QA, and short-horizon prediction use their
  corresponding prompts.
- Reflection and consolidation: Qwen3-VL with temperature 0.1 and maximum 4096
  output tokens. Generated semantic statements are grounded against factual
  event evidence before insertion.
- Retrieval: Qwen3-Embedding-4B dense retrieval, `K=5`. Visual frames are the
  representative frames associated with the retrieved episodic events.
- Response generation: temperature 1.0, maximum 8192 output tokens, and five
  independent runs. A response that cannot be parsed is counted as incorrect.
- Evaluation coverage: EgoLifeQA uses `A1_JAKE`; Ego-R1 uses all six public
  subjects. This produces seven subject/dataset jobs per model and repeat.

The defaults in `eval_retrieval_qa.py` and `configs/paper_eval.example.json`
implement this protocol.

## Why exact scores can still differ

The paper reports stochastic API/model inference. Exact scores may vary with
the model checkpoint revision, serving engine, chat template, decoding
implementation, CUDA kernels, generated-memory snapshot, and dataset version.
For a defensible comparison, record these versions and regenerate all methods
from the same memory snapshot.

## Archived-run compatibility

Some development runs made before the paper protocol was finalized used
temperature 0, 1024 response tokens, semantic `K=8`, and three repeats for the
memory ablation. Those settings are not the defaults here. The evaluator keeps
`--caption-roots` and `--use-benchmark-qa-as-memory` only for auditing archived
runs. The latter can expose benchmark answers to retrieval and must not be used
for a clean benchmark evaluation.

No archived result files or precomputed memories are distributed.
