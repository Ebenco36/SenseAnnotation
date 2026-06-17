import csv
import json
import subprocess
import sys
from pathlib import Path


def _write_annotations(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "x",
        "doi",
        "disease",
        "population",
        "revised_population",
        "outcome",
        "revised_outcome",
        "topic",
        "revised_topic",
        "study_type",
        "revised_study_type",
        "review_type",
        "revised_review_type",
        "num_studies",
        "num_participants",
        "date_of_last_lit",
        "other_diseases",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_texts(path: Path, rows: list[dict]) -> None:
    fieldnames = ["primary_id", "doi", "title", "abstract", "journal", "year", "source"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_validate_annotation_csv_rejects_unknown_labels(tmp_path: Path):
    annotations = tmp_path / "annotations.csv"
    _write_annotations(
        annotations,
        [
            {
                "x": "1",
                "doi": "10.1000/a",
                "disease": "covid_19",
                "population": "",
                "revised_population": "adults, made_up_group",
                "outcome": "",
                "revised_outcome": "NA",
                "topic": "",
                "revised_topic": "safety",
                "study_type": "",
                "revised_study_type": "cohort",
                "review_type": "",
                "revised_review_type": "systematic_review",
                "num_studies": "12",
                "num_participants": "200",
                "date_of_last_lit": "29 August 2014",
                "other_diseases": "",
            }
        ],
    )
    report_path = tmp_path / "report.json"
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_annotation_csv.py"
    result = subprocess.run(
        [sys.executable, str(script_path), "--annotations", str(annotations), "--output-report", str(report_path)],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    report = json.loads(report_path.read_text())
    assert report["status"] == "failed"
    assert any("revised_population:unknown_labels:made_up_group" in ",".join(item["errors"]) for item in report["fatal_errors"] if item["errors"])


def test_refresh_gold_dataset_updates_existing_and_adds_new(tmp_path: Path):
    annotations = tmp_path / "annotations.csv"
    texts = tmp_path / "texts.csv"
    existing_gold = tmp_path / "gold.jsonl"
    output_gold = tmp_path / "gold_updated.jsonl"
    report_path = tmp_path / "refresh_report.json"

    _write_annotations(
        annotations,
        [
            {
                "x": "1",
                "doi": "10.1000/a",
                "disease": "covid_19",
                "population": "",
                "revised_population": "adults",
                "outcome": "",
                "revised_outcome": "infection",
                "topic": "",
                "revised_topic": "safety",
                "study_type": "",
                "revised_study_type": "cohort",
                "review_type": "",
                "revised_review_type": "systematic_review",
                "num_studies": "12",
                "num_participants": "200",
                "date_of_last_lit": "29 August 2014",
                "other_diseases": "",
            },
            {
                "x": "2",
                "doi": "10.1000/b",
                "disease": "measles",
                "population": "",
                "revised_population": "children",
                "outcome": "",
                "revised_outcome": "infection",
                "topic": "",
                "revised_topic": "coverage",
                "study_type": "",
                "revised_study_type": "cross_sectional",
                "review_type": "",
                "revised_review_type": "systematic_review",
                "num_studies": "9",
                "num_participants": "450",
                "date_of_last_lit": "November 2021",
                "other_diseases": "",
            },
        ],
    )
    _write_texts(
        texts,
        [
            {
                "primary_id": "10",
                "doi": "10.1000/a",
                "title": "Paper A",
                "abstract": "Abstract A",
                "journal": "Journal A",
                "year": "2024",
                "source": "Medline",
            },
            {
                "primary_id": "11",
                "doi": "10.1000/b",
                "title": "Paper B",
                "abstract": "Abstract B",
                "journal": "Journal B",
                "year": "2025",
                "source": "LOVE",
            },
        ],
    )
    existing_gold.write_text(
        json.dumps(
            {
                "example_id": "old",
                "doi": "10.1000/a",
                "input_text": "Title: Old\n\nAbstract: Old",
                "metadata": {"journal": "Old", "year": "2020", "source": "Old"},
                "labels": {"disease": "influenza", "revised_population": ["adults"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "refresh_gold_dataset.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--annotations",
            str(annotations),
            "--texts",
            str(texts),
            "--existing-gold",
            str(existing_gold),
            "--output-gold",
            str(output_gold),
            "--output-report",
            str(report_path),
            "--merge-strategy",
            "update",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(result.stdout)
    assert report["status"] == "success"
    assert report["added"] == 1
    assert report["updated"] == 1

    rows = [json.loads(line) for line in output_gold.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    by_doi = {row["doi"]: row for row in rows}
    assert by_doi["10.1000/a"]["labels"]["disease"] == "covid_19"
    assert by_doi["10.1000/a"]["labels"]["date_of_last_lit"] == "2014-08-29"
    assert by_doi["10.1000/b"]["labels"]["date_of_last_lit"] == "2021-11"
