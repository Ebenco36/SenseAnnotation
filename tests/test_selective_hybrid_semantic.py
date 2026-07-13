from __future__ import annotations

import pytest

pytest.skip(
    "Legacy selective_hybrid_semantic module was intentionally removed in commit 1ac1ce6; "
    "production now uses the active VaxScope/heterogeneous_finetuned path.",
    allow_module_level=True,
)

import json
from pathlib import Path

from annotation_modeling.io_utils import write_jsonl
from annotation_modeling.selective_hybrid_semantic import load_model_bundle, predict_rows, train_selective_hybrid_semantic


def _make_gold_rows():
    rows = []
    for idx in range(10):
        topic = "safety" if idx % 2 == 0 else "infection"
        outcome = "hospitalization" if idx % 2 == 0 else "infection"
        population = "children" if idx % 2 == 0 else "adolescents"
        study_type = "systematic_review" if idx % 2 == 0 else "meta_analysis"
        review_type = "systematic_review" if idx % 2 == 0 else "rapid_review"
        rows.append(
            {
                "doi": f"10.1000/gold{idx}",
                "input_text": f"covid children vaccine {topic} review hospitalization infection {idx}",
                "labels": {
                    "disease": "covid_19",
                    "revised_population": [population],
                    "revised_topic": [topic],
                    "revised_outcome": [outcome],
                    "revised_study_type": [study_type],
                    "revised_review_type": [review_type],
                    "other_diseases": [],
                },
            }
        )
    return rows


def _make_weak_rows():
    rows = []
    for idx in range(12):
        topic = "safety" if idx % 2 == 0 else "infection"
        outcome = "hospitalization" if idx % 2 == 0 else "infection"
        population = "children" if idx % 2 == 0 else "adolescents"
        study_type = "systematic_review" if idx % 2 == 0 else "meta_analysis"
        review_type = "systematic_review" if idx % 2 == 0 else "rapid_review"
        rows.append(
            {
                "doi": f"10.1000/weak{idx}",
                "input_text": f"covid children vaccine {topic} review hospitalization infection weak {idx}",
                "has_weak_signal": True,
                "weak_labels": {
                    "disease": "covid_19",
                    "revised_population": [population],
                    "revised_topic": [topic],
                    "revised_outcome": [outcome],
                    "revised_study_type": [study_type],
                    "revised_review_type": [review_type],
                    "other_diseases": [],
                },
                "weak_task_confidences": {
                    "disease": 0.9,
                    "revised_population": 0.8,
                    "revised_topic": 0.8,
                    "revised_outcome": 0.8,
                    "revised_study_type": 0.8,
                    "revised_review_type": 0.9,
                    "other_diseases": 0.0,
                },
            }
        )
    return rows


def test_train_selective_hybrid_semantic_and_predict(tmp_path: Path):
    gold_path = tmp_path / "gold.jsonl"
    weak_path = tmp_path / "weak.jsonl"
    model_dir = tmp_path / "hybrid"
    write_jsonl(gold_path, _make_gold_rows())
    write_jsonl(weak_path, _make_weak_rows())

    report = train_selective_hybrid_semantic(
        gold_dataset_path=gold_path,
        weak_dataset_path=weak_path,
        output_model_dir=model_dir,
        routed_tasks=["revised_outcome"],
        epochs=1,
        batch_size=2,
        max_length=64,
        max_steps=1,
        local_files_only=True,
        gold_repeats=2,
        max_weak_to_gold_ratio=1.0,
        max_weak_examples_per_task=8,
        min_weak_task_confidence=0.75,
    )
    assert report["status"] == "success"
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["routed_tasks"] == ["revised_outcome"]
    assert manifest["metrics"]["revised_outcome"]["selected_component"] == "fine_tuned"
    assert manifest["metrics"]["disease"]["selected_component"] == "ogmra_ws"

    bundle = load_model_bundle(model_dir)
    predictions = predict_rows(
        bundle,
        [
            {
                "primary_id": 1,
                "doi": "10.1000/test1",
                "title": "Test paper",
                "abstract": "covid children vaccine safety review hospitalization",
                "input_text": "covid children vaccine safety review hospitalization",
            }
        ],
        abstain_below=0.0,
    )
    assert len(predictions) == 1
    prediction = predictions[0]
    assert prediction["abstained"] is False
    assert prediction["raw_payload"]["predictor"] == "selective_hybrid_semantic_v1"
    assert "revised_outcome" in prediction["normalized_payload"]
