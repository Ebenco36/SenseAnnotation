import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.annotation_refresh_pipeline import run_annotation_refresh_pipeline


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
    fieldnames = ["primary_id", "doi", "title", "abstract", "journal", "year", "source", "text", "text_source"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_annotation_refresh_pipeline_runs_end_to_end(tmp_path: Path):
    annotations = tmp_path / "annotations.csv"
    texts = tmp_path / "texts.csv"
    existing_gold = tmp_path / "gold.jsonl"
    output_root = tmp_path / "pipeline_output"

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
            }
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
                "text": (
                    "Appendix boilerplate. "
                    "We included 12 studies. "
                    "The review covered 200 participants. "
                    "Databases were searched through 29 August 2014."
                ),
                "text_source": "cached_pdf",
                "journal": "Journal A",
                "year": "2024",
                "source": "Medline",
            }
        ],
    )
    existing_gold.write_text("", encoding="utf-8")

    def fake_builder(**kwargs):
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "production_bundle_manifest.json").write_text('{"status":"success"}\n', encoding="utf-8")
        return {"status": "success", "recommended_profile": "ogmra_default"}

    manifest = run_annotation_refresh_pipeline(
        annotations_path=annotations,
        texts_path=texts,
        existing_gold_path=existing_gold,
        output_root=output_root,
        skip_production_bundle=False,
        weak_dataset_path="weak.jsonl",
        production_bundle_builder=fake_builder,
        bundle_training_config={"seed": 42},
        text_mode="auto",
    )

    assert manifest["status"] == "success"
    assert (output_root / "annotation_validation_report.json").exists()
    assert (output_root / "annotations_normalized.csv").exists()
    assert (output_root / "annotation_gold_refreshed.jsonl").exists()
    assert (output_root / "gold_refresh_report.json").exists()
    assert (output_root / "text_source_analysis_report.json").exists()
    assert (output_root / "annotation_refresh_pipeline_manifest.json").exists()
    assert manifest["reports"]["production_bundle"]["recommended_profile"] == "ogmra_default"
    assert manifest["reports"]["text_source_analysis"]["status"] == "success"
    gold_rows = [
        json.loads(line)
        for line in (output_root / "annotation_gold_refreshed.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(gold_rows) == 1
    assert gold_rows[0]["metadata"]["text_source"] == "cached_pdf"
    assert gold_rows[0]["metadata"]["input_text_mode"] == "hybrid_review_focused"
    assert "12 studies" in gold_rows[0]["input_text"]


def test_annotation_refresh_pipeline_fails_on_missing_text_by_default(tmp_path: Path):
    annotations = tmp_path / "annotations.csv"
    texts = tmp_path / "texts.csv"
    existing_gold = tmp_path / "gold.jsonl"
    output_root = tmp_path / "pipeline_output"

    _write_annotations(
        annotations,
        [
            {
                "x": "1",
                "doi": "10.1000/missing",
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
            }
        ],
    )
    _write_texts(texts, [])
    existing_gold.write_text("", encoding="utf-8")

    manifest = run_annotation_refresh_pipeline(
        annotations_path=annotations,
        texts_path=texts,
        existing_gold_path=existing_gold,
        output_root=output_root,
        skip_production_bundle=True,
    )

    assert manifest["status"] == "failed"
    assert manifest["stage"] == "gold_refresh"
    report = json.loads((output_root / "gold_refresh_report.json").read_text(encoding="utf-8"))
    assert report["missing_text_count"] == 1
