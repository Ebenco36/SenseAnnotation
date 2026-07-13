import json
import importlib.util
from pathlib import Path

import pytest


pytest.skip(
    "Legacy repeated-split evaluator imports OGMRA modules removed in commit 1ac1ce6; "
    "the deployable annotation path is covered by current vaxscope/model-registry tests.",
    allow_module_level=True,
)


def test_evaluate_finetuned_semantic_repeated_splits_smoke(tmp_path):
    gold_path = tmp_path / "gold.jsonl"
    gold_rows = [
        {"example_id": "1", "doi": "10.1/a", "input_text": "COVID-19 vaccine safety systematic review in adults.", "labels": {"disease": "covid_19"}},
        {"example_id": "2", "doi": "10.1/b", "input_text": "Influenza vaccine coverage review in children.", "labels": {"disease": "influenza"}},
        {"example_id": "3", "doi": "10.1/c", "input_text": "HPV vaccine acceptance systematic review among adolescents.", "labels": {"disease": "human_papillomavirus"}},
        {"example_id": "4", "doi": "10.1/d", "input_text": "Measles infection outcomes review in children.", "labels": {"disease": "measles"}},
        {"example_id": "5", "doi": "10.1/e", "input_text": "Tetanus vaccine immunogenicity systematic review.", "labels": {"disease": "tetanus"}},
        {"example_id": "6", "doi": "10.1/f", "input_text": "Dengue vaccine modelling review in all ages.", "labels": {"disease": "dengue"}},
        {"example_id": "7", "doi": "10.1/g", "input_text": "Hepatitis B vaccination risk factor review.", "labels": {"disease": "hepatitis_B"}},
        {"example_id": "8", "doi": "10.1/h", "input_text": "Melanoma vaccine trial review in adults.", "labels": {"disease": "melanoma"}},
    ]
    gold_path.write_text("".join(json.dumps(row) + "\n" for row in gold_rows), encoding="utf-8")

    weak_path = tmp_path / "weak.jsonl"
    weak_rows = [
        {
            "primary_id": index + 1,
            "doi": f"10.2/{index}",
            "input_text": row["input_text"],
            "weak_labels": {"disease": row["labels"]["disease"]},
            "has_weak_signal": True,
        }
        for index, row in enumerate(gold_rows)
    ]
    weak_path.write_text("".join(json.dumps(row) + "\n" for row in weak_rows), encoding="utf-8")

    output_path = tmp_path / "report.json"
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_finetuned_semantic_repeated_splits.py"
    spec = importlib.util.spec_from_file_location("eval_finetuned_repeated", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    old_argv = __import__("sys").argv
    __import__("sys").argv = [
        str(script_path),
        "--gold-dataset",
        str(gold_path),
        "--weak-dataset",
        str(weak_path),
        "--output",
        str(output_path),
        "--repeats",
        "1",
        "--gold-repeats",
        "2",
        "--backbone",
        "distilbert-base-uncased",
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--max-length",
        "64",
        "--max-steps",
        "1",
        "--local-files-only",
        "--tasks",
        "disease",
    ]
    try:
        assert module.main() == 0
    finally:
        __import__("sys").argv = old_argv

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["status"] == "success"
    assert report["tasks"] == ["disease"]
    disease = report["comparison"]["disease"]["accuracy"]
    assert "baseline" in disease
    assert "ogmra_ws" in disease
    assert "fine_tuned_semantic" in disease
