from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from annotation_modeling.io_utils import write_jsonl


pytest.skip(
    "Legacy selective-hybrid evaluator imports model variants removed in commit 1ac1ce6; "
    "the deployable annotation path is covered by current vaxscope/model-registry tests.",
    allow_module_level=True,
)


def test_evaluate_selective_hybrid_semantic_smoke(tmp_path: Path):
    gold_rows = []
    weak_rows = []
    for idx in range(10):
        topic = "safety" if idx % 2 == 0 else "infection"
        outcome = "hospitalization" if idx % 2 == 0 else "infection"
        population = "children" if idx % 2 == 0 else "adolescents"
        study_type = "systematic_review" if idx % 2 == 0 else "meta_analysis"
        review_type = "systematic_review" if idx % 2 == 0 else "rapid_review"
        gold_rows.append(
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
        weak_rows.append(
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

    gold_path = tmp_path / "gold.jsonl"
    weak_path = tmp_path / "weak.jsonl"
    output_path = tmp_path / "report.json"
    write_jsonl(gold_path, gold_rows)
    write_jsonl(weak_path, weak_rows)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_selective_hybrid_semantic.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--gold-dataset",
            str(gold_path),
            "--weak-dataset",
            str(weak_path),
            "--output",
            str(output_path),
            "--routed-tasks",
            "revised_outcome",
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
            "--max-weak-to-gold-ratio",
            "1.0",
            "--max-weak-examples-per-task",
            "8",
            "--min-weak-task-confidence",
            "0.75",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["status"] == "success"
    assert report["routed_tasks"] == ["revised_outcome"]
    assert "revised_outcome" in report["comparison"]
    assert result.returncode == 0
