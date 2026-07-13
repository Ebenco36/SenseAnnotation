import json

import pytest

from annotation_modeling.fine_tuned_semantic import predict_dataset, train_finetuned_semantic
from annotation_modeling.io_utils import load_jsonl


def test_train_and_predict_fine_tuned_semantic_smoke(tmp_path):
    pytest.importorskip("accelerate", reason="Fine-tuning smoke test requires the optional training dependency set.")
    gold_path = tmp_path / "gold.jsonl"
    rows = [
        {"example_id": "1", "doi": "10.1/a", "input_text": "COVID-19 vaccine safety systematic review in adults.", "labels": {"disease": "covid_19"}},
        {"example_id": "2", "doi": "10.1/b", "input_text": "Influenza vaccine coverage meta-analysis in children.", "labels": {"disease": "influenza"}},
        {"example_id": "3", "doi": "10.1/c", "input_text": "HPV vaccine acceptance systematic review among adolescents.", "labels": {"disease": "human_papillomavirus"}},
        {"example_id": "4", "doi": "10.1/d", "input_text": "Measles infection outcomes review in children.", "labels": {"disease": "measles"}},
        {"example_id": "5", "doi": "10.1/e", "input_text": "Tetanus vaccine immunogenicity systematic review.", "labels": {"disease": "tetanus"}},
        {"example_id": "6", "doi": "10.1/f", "input_text": "Dengue vaccine modelling review in all ages.", "labels": {"disease": "dengue"}},
        {"example_id": "7", "doi": "10.1/g", "input_text": "Hepatitis B vaccination risk factor review.", "labels": {"disease": "hepatitis_B"}},
        {"example_id": "8", "doi": "10.1/h", "input_text": "Melanoma vaccine trial review in adults.", "labels": {"disease": "melanoma"}},
    ]
    with gold_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    model_dir = tmp_path / "finetuned"
    report = train_finetuned_semantic(
        gold_dataset_path=gold_path,
        output_model_dir=model_dir,
        backbone="distilbert-base-uncased",
        holdout_fraction=0.25,
        seed=42,
        epochs=1,
        batch_size=2,
        max_length=64,
        max_steps=1,
        local_files_only=True,
        tasks=["disease"],
    )
    assert report["status"] == "success"
    assert "disease" in report["trained_tasks"]

    candidates_path = tmp_path / "candidates.jsonl"
    candidate_rows = [
        {
            "primary_id": 1,
            "doi": "10.2/x",
            "title": "COVID-19 vaccine safety",
            "abstract": "systematic review in adults",
            "input_text": "COVID-19 vaccine safety systematic review in adults.",
        }
    ]
    with candidates_path.open("w", encoding="utf-8") as handle:
        for row in candidate_rows:
            handle.write(json.dumps(row) + "\n")

    output_path = tmp_path / "predictions.jsonl"
    predict_report = predict_dataset(model_dir=model_dir, candidates_path=candidates_path, output_path=output_path)
    assert predict_report["status"] == "success"
    predictions = load_jsonl(output_path)
    assert len(predictions) == 1
    assert predictions[0]["primary_id"] == 1
    assert predictions[0]["prediction_status"] in {"predicted", "abstained"}
