import json
import subprocess
import sys
from pathlib import Path


def test_prepare_balanced_annotation_batches_smoke(tmp_path: Path):
    queue = {
        "gold_label_counts": {
            "revised_population": {"adults": 20, "newborn": 1},
            "revised_topic": {"safety": 20, "economic_aspects": 1},
            "revised_study_type": {"cohort": 12, "qualitative": 1},
        },
        "candidates": [
            {
                "primary_id": 1,
                "doi": "10.1/a",
                "title": "A",
                "task_focus": ["revised_population", "revised_topic", "revised_study_type"],
                "priority_score": 6.0,
                "task_reasons": [
                    {"task_name": "revised_population", "weak_labels": ["adults"], "weak_confidence": 0.7},
                    {"task_name": "revised_topic", "weak_labels": ["safety"], "weak_confidence": 0.7},
                    {"task_name": "revised_study_type", "weak_labels": ["cohort"], "weak_confidence": 0.7},
                ],
            },
            {
                "primary_id": 2,
                "doi": "10.1/b",
                "title": "B",
                "task_focus": ["revised_population", "revised_topic", "revised_study_type"],
                "priority_score": 4.0,
                "task_reasons": [
                    {"task_name": "revised_population", "weak_labels": ["newborn"], "weak_confidence": 0.7},
                    {"task_name": "revised_topic", "weak_labels": ["economic_aspects"], "weak_confidence": 0.7},
                    {"task_name": "revised_study_type", "weak_labels": ["qualitative"], "weak_confidence": 0.7},
                ],
            },
        ],
    }

    queue_path = tmp_path / "queue.json"
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    output_json = tmp_path / "balanced.json"
    output_prefix = tmp_path / "balanced"
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_balanced_annotation_batches.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--queue",
            str(queue_path),
            "--output-json",
            str(output_json),
            "--output-csv-prefix",
            str(output_prefix),
            "--batch-size",
            "1",
            "--batch-count",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(result.stdout)
    assert report["status"] == "success"
    assert report["selected_total"] == 1
    first = report["batches"][0][0]
    assert first["doi"] == "10.1/b"
    assert (tmp_path / "balanced_batch_01.csv").exists()
    assert (tmp_path / "balanced_all.csv").exists()
