from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from annotation_modeling.io_utils import write_jsonl


def test_build_priority_queue_ranks_underrepresented_and_disagreed_candidates(tmp_path: Path):
    gold_path = tmp_path / "gold.jsonl"
    weak_path = tmp_path / "weak.jsonl"
    ogmra_path = tmp_path / "ogmra.jsonl"
    alt_path = tmp_path / "alt.jsonl"
    output_json = tmp_path / "queue.json"
    output_csv = tmp_path / "queue.csv"

    write_jsonl(
        gold_path,
        [
            {
                "example_id": "1",
                "doi": "10.1/a",
                "labels": {
                    "revised_population": ["adults"],
                    "revised_topic": ["coverage"],
                    "revised_study_type": ["cohort"],
                },
            },
            {
                "example_id": "2",
                "doi": "10.1/b",
                "labels": {
                    "revised_population": ["adults"],
                    "revised_topic": ["coverage"],
                    "revised_study_type": ["cohort"],
                },
            },
        ],
    )
    write_jsonl(
        weak_path,
        [
            {
                "primary_id": 10,
                "doi": "10.1/x",
                "title": "Rare mixed-method paper",
                "journal": "J1",
                "year": 2024,
                "source": "Medline",
                "input_text": "x",
                "has_weak_signal": True,
                "weak_labels": {
                    "revised_population": ["adolescents"],
                    "revised_topic": ["acceptance"],
                    "revised_study_type": ["mixed_method"],
                },
                "weak_task_confidences": {
                    "revised_population": 0.7,
                    "revised_topic": 0.7,
                    "revised_study_type": 0.8,
                },
            },
            {
                "primary_id": 11,
                "doi": "10.1/y",
                "title": "Common cohort paper",
                "journal": "J2",
                "year": 2024,
                "source": "Medline",
                "input_text": "y",
                "has_weak_signal": True,
                "weak_labels": {
                    "revised_population": ["adults"],
                    "revised_topic": ["coverage"],
                    "revised_study_type": ["cohort"],
                },
                "weak_task_confidences": {
                    "revised_population": 0.9,
                    "revised_topic": 0.9,
                    "revised_study_type": 0.9,
                },
            },
        ],
    )
    write_jsonl(
        ogmra_path,
        [
            {"primary_id": 10, "doi": "10.1/x", "normalized_payload": {"revised_topic": ["coverage"]}},
            {"primary_id": 11, "doi": "10.1/y", "normalized_payload": {"revised_topic": ["coverage"]}},
        ],
    )
    write_jsonl(
        alt_path,
        [
            {"primary_id": 10, "doi": "10.1/x", "normalized_payload": {"revised_topic": ["acceptance"]}},
            {"primary_id": 11, "doi": "10.1/y", "normalized_payload": {"revised_topic": ["coverage"]}},
        ],
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_annotation_priority_queue.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--gold-dataset",
            str(gold_path),
            "--weak-dataset",
            str(weak_path),
            "--output-json",
            str(output_json),
            "--output-csv",
            str(output_csv),
            "--ogmra-predictions",
            str(ogmra_path),
            "--alternate-predictions",
            str(alt_path),
            "--limit",
            "10",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(result.stdout)
    assert report["status"] == "success"
    assert report["selected_count"] == 2
    assert report["candidates"][0]["doi"] == "10.1/x"
    assert "revised_topic" in report["candidates"][0]["task_focus"]
    saved = json.loads(output_json.read_text(encoding="utf-8"))
    assert saved["candidates"][0]["doi"] == "10.1/x"
    assert output_csv.exists()
