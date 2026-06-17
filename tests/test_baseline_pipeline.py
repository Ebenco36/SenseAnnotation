import json
from pathlib import Path

from annotation_modeling.baseline_model import predict_dataset, train_baseline
from annotation_modeling.io_utils import load_jsonl


def test_train_and_predict_baseline_pipeline(tmp_path):
    dataset_path = tmp_path / "gold.jsonl"
    dataset_rows = [
        {
            "example_id": "1",
            "doi": "10.1000/a",
            "input_text": "Title: COVID-19 vaccine safety in adults\n\nAbstract: systematic review of adverse events and effectiveness.",
            "metadata": {"journal": "J", "year": "2024", "source": "Medline"},
            "labels": {
                "disease": "covid_19",
                "revised_population": ["adults"],
                "revised_topic": ["safety", "efficacy_effectiveness"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["systematic_review"],
                "other_diseases": ["influenza"],
                "num_studies": "12",
                "num_participants": "1200",
                "date_of_last_lit": "2024-01",
            },
        },
        {
            "example_id": "2",
            "doi": "10.1000/b",
            "input_text": "Title: Influenza vaccine coverage in children\n\nAbstract: meta-analysis of uptake and vaccination rates.",
            "metadata": {"journal": "J", "year": "2024", "source": "Medline"},
            "labels": {
                "disease": "influenza",
                "revised_population": ["children"],
                "revised_topic": ["coverage"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["meta_analysis"],
                "other_diseases": [],
                "num_studies": "8",
                "num_participants": "850",
                "date_of_last_lit": "2023-06",
            },
        },
        {
            "example_id": "3",
            "doi": "10.1000/c",
            "input_text": "Title: HPV vaccine acceptance among adolescents and parents\n\nAbstract: systematic review of attitudes and hesitancy.",
            "metadata": {"journal": "J", "year": "2024", "source": "Medline"},
            "labels": {
                "disease": "human_papillomavirus",
                "revised_population": ["adolescents", "parents_caregivers"],
                "revised_topic": ["acceptance"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["systematic_review"],
                "other_diseases": ["tetanus"],
                "num_studies": "6",
                "num_participants": "300",
                "date_of_last_lit": "2022-03",
            },
        },
        {
            "example_id": "4",
            "doi": "10.1000/d",
            "input_text": "Title: Measles infection outcomes in children\n\nAbstract: cohort review on hospitalization and mortality.",
            "metadata": {"journal": "J", "year": "2024", "source": "Medline"},
            "labels": {
                "disease": "measles",
                "revised_population": ["children"],
                "revised_topic": [],
                "revised_outcome": ["hospitalization", "death"],
                "revised_study_type": ["cohort"],
                "revised_review_type": ["systematic_review"],
                "other_diseases": [],
                "num_studies": "4",
                "num_participants": "500",
                "date_of_last_lit": "2021-09",
            },
        },
    ]
    with dataset_path.open("w", encoding="utf-8") as handle:
        for row in dataset_rows:
            handle.write(json.dumps(row) + "\n")

    model_path = tmp_path / "baseline.pkl"
    train_report = train_baseline(dataset_path=dataset_path, output_model_path=model_path, holdout_fraction=0.25, seed=42)
    assert train_report["status"] == "success"
    assert model_path.exists()

    candidates_path = tmp_path / "candidates.jsonl"
    candidate_rows = [
        {
            "primary_id": 1,
            "doi": "10.2000/x",
            "title": "COVID-19 vaccine safety",
            "abstract": "Adults were studied in a systematic review of 12 studies with 1200 participants through January 2024 on adverse events and effectiveness.",
            "journal": "J",
            "year": 2025,
            "source": "Medline",
            "input_text": "COVID-19 and influenza vaccine safety\n\nAdults were studied in a systematic review of 12 studies with 1200 participants through January 2024 on adverse events and effectiveness.",
        }
    ]
    with candidates_path.open("w", encoding="utf-8") as handle:
        for row in candidate_rows:
            handle.write(json.dumps(row) + "\n")

    output_path = tmp_path / "predictions.jsonl"
    predict_report = predict_dataset(model_path=model_path, candidates_path=candidates_path, output_path=output_path)
    assert predict_report["status"] == "success"
    assert output_path.exists()

    predictions = load_jsonl(output_path)
    assert len(predictions) == 1
    assert predictions[0]["primary_id"] == 1
    assert "prediction_status" in predictions[0]
    assert "labels" in predictions[0]
    if predictions[0]["prediction_status"] == "predicted":
        payload = predictions[0]["normalized_payload"] or {}
        assert payload.get("num_studies") == "12"
        assert payload.get("num_participants") == "1200"
        assert payload.get("date_of_last_lit") == "2024-01"
