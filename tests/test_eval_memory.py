import json
from pathlib import Path

import eval_retrieval_qa as evaluation
from summarize_results import summarize


def test_loads_aemagent_generated_episodic_memory(tmp_path: Path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"frame")
    memory = tmp_path / "episodic.jsonl"
    event = {
        "ego_name": "Jake",
        "day": "DAY1",
        "event_id": 7,
        "event_time_label": "10150000 to 10150500",
        "representative_frame_path": str(frame),
        "caption": {"overall caption": "Jake makes coffee while talking."},
        "qa": {
            "curiosity_qna": [
                {"question": "What is Jake making?", "answer": "Coffee."},
                {"question": "Is he alone?", "answer": "The audio suggests another person is nearby."},
            ]
        },
    }
    memory.write_text(json.dumps(event) + "\n", encoding="utf-8")

    captions, qa_items = evaluation.load_episodic_memories([memory], "A1_JAKE", "Jake")

    assert len(captions) == 1
    assert captions[0].text == "Jake makes coffee while talking."
    assert captions[0].meta["frame_path"] == str(frame)
    assert len(qa_items) == 2
    assert "Coffee" in qa_items[0].text


def test_summary_counts_missing_predictions_as_incorrect():
    rows = [
        {
            "ID": "1",
            "dataset": "egor1",
            "model": "model",
            "retriever": "dense",
            "memory_components": ["visual", "caption", "qa", "semantic"],
            "top_k": 5,
            "semantic_top_k": 5,
            "repeat_id": 1,
            "correct": True,
            "type": "EventRecall",
            "retrieval_time_s": 0.1,
            "inference_time_s": 1.0,
            "total_time_s": 1.1,
        },
        {
            "ID": "2",
            "dataset": "egor1",
            "model": "model",
            "retriever": "dense",
            "memory_components": ["visual", "caption", "qa", "semantic"],
            "top_k": 5,
            "semantic_top_k": 5,
            "repeat_id": 1,
            "correct": None,
            "type": "EventRecall",
            "retrieval_time_s": 0.2,
            "inference_time_s": 1.2,
            "total_time_s": 1.4,
        },
    ]

    result = summarize(rows)[0]

    assert result["mean_accuracy"] == 50.0
    assert result["repeat_metrics"][0]["samples"] == 2


def test_prediction_parser_accepts_strict_json():
    pred, reason = evaluation.parse_prediction(
        '{"mcq_prediction":"C","justification":"visible evidence"}'
    )
    assert pred == "C"
    assert reason == "visible evidence"
