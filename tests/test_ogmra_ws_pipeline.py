import pytest

pytest.skip(
    "Legacy ogmra_ws_model module was intentionally removed in commit 1ac1ce6; "
    "production no longer ships this model path.",
    allow_module_level=True,
)

import json

from annotation_modeling.io_utils import load_jsonl
from annotation_modeling.ogmra_ws_model import predict_dataset, train_ogmra_ws
from annotation_modeling.ontology import normalize_disease_label, normalize_multilabel, project_prediction_payload


def test_ontology_projection_normalizes_aliases_and_review_hierarchy():
    assert normalize_disease_label("human_papillomavirus_hpv") == "human_papillomavirus"
    assert normalize_multilabel("revised_review_type", ["meta_analysis"]) == ["meta_analysis", "systematic_review"]

    payload = project_prediction_payload(
        {
            "disease": "human_papillomavirus_hpv",
            "revised_review_type": ["meta_analysis"],
            "other_diseases": ["vaccine-preventable diseases", "human_papillomavirus_hpv"],
        }
    )
    assert payload["disease"] == "human_papillomavirus"
    assert payload["revised_review_type"] == ["meta_analysis", "systematic_review"]
    assert payload["other_diseases"] == ["vaccine_preventable_diseases", "human_papillomavirus"]


def test_train_and_predict_ogmra_ws_pipeline(tmp_path):
    gold_path = tmp_path / "gold.jsonl"
    gold_rows = [
        {
            "example_id": "1",
            "doi": "10.1000/a",
            "input_text": "Title: COVID-19 vaccine safety in adults\n\nAbstract: systematic review of adverse events and effectiveness.",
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
            "labels": {
                "disease": "human_papillomavirus_hpv",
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
        {
            "example_id": "5",
            "doi": "10.1000/e",
            "input_text": "Title: Tetanus vaccine immunogenicity in adults\n\nAbstract: systematic review of antibody response.",
            "labels": {
                "disease": "tetanus",
                "revised_population": ["adults"],
                "revised_topic": ["immunogenicity"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["systematic_review"],
                "other_diseases": [],
                "num_studies": "5",
                "num_participants": "450",
                "date_of_last_lit": "2020-12",
            },
        },
        {
            "example_id": "6",
            "doi": "10.1000/f",
            "input_text": "Title: Dengue vaccine modelling in all ages\n\nAbstract: systematic review using simulation models.",
            "labels": {
                "disease": "dengue",
                "revised_population": ["all_age_groups"],
                "revised_topic": ["modelling"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["systematic_review"],
                "other_diseases": [],
                "num_studies": "7",
                "num_participants": "600",
                "date_of_last_lit": "2019-08",
            },
        },
        {
            "example_id": "7",
            "doi": "10.1000/g",
            "input_text": "Title: Hepatitis B vaccine risk factors in healthcare workers\n\nAbstract: systematic review of determinants.",
            "labels": {
                "disease": "hepatitis_B",
                "revised_population": ["healthcare_workers"],
                "revised_topic": ["risk_factor"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["systematic_review"],
                "other_diseases": [],
                "num_studies": "9",
                "num_participants": "900",
                "date_of_last_lit": "2021-05",
            },
        },
        {
            "example_id": "8",
            "doi": "10.1000/h",
            "input_text": "Title: Melanoma vaccine trials in adults\n\nAbstract: randomized controlled trial review.",
            "labels": {
                "disease": "melanoma",
                "revised_population": ["adults"],
                "revised_topic": [],
                "revised_outcome": [],
                "revised_study_type": ["RCT"],
                "revised_review_type": ["systematic_review"],
                "other_diseases": [],
                "num_studies": "10",
                "num_participants": "1000",
                "date_of_last_lit": "2022-11",
            },
        },
    ]
    with gold_path.open("w", encoding="utf-8") as handle:
        for row in gold_rows:
            handle.write(json.dumps(row) + "\n")

    weak_path = tmp_path / "weak.jsonl"
    weak_rows = [
        {
            "doi": "10.9000/1",
            "primary_id": 1,
            "input_text": "COVID-19 vaccine safety and effectiveness in adults. Systematic review.",
            "weak_labels": {
                "disease": "covid_19",
                "revised_population": ["adults"],
                "revised_topic": ["safety", "efficacy_effectiveness"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["systematic_review"],
                "other_diseases": ["influenza"],
            },
            "has_weak_signal": True,
        },
        {
            "doi": "10.9000/2",
            "primary_id": 2,
            "input_text": "Influenza vaccination coverage in children. Meta-analysis.",
            "weak_labels": {
                "disease": "influenza",
                "revised_population": ["children"],
                "revised_topic": ["coverage"],
                "revised_outcome": [],
                "revised_study_type": [],
                "revised_review_type": ["meta_analysis"],
                "other_diseases": [],
            },
            "has_weak_signal": True,
        },
    ]
    with weak_path.open("w", encoding="utf-8") as handle:
        for row in weak_rows:
            handle.write(json.dumps(row) + "\n")

    model_path = tmp_path / "ogmra_ws.pkl"
    train_report = train_ogmra_ws(gold_dataset_path=gold_path, weak_dataset_path=weak_path, output_model_path=model_path, holdout_fraction=0.25, seed=42, gold_repeats=3)
    assert train_report["status"] == "success"
    assert model_path.exists()
    assert "disease" in train_report["trained_tasks"]

    candidates_path = tmp_path / "candidates.jsonl"
    candidate_rows = [
        {
            "primary_id": 100,
            "doi": "10.9999/x",
            "title": "HPV vaccine acceptance",
            "abstract": "Adolescents and parents in a systematic review of hesitancy including 6 studies with 300 participants through March 2022.",
            "input_text": "HPV vaccine acceptance\n\nAdolescents and parents in a systematic review of hesitancy including 6 studies with 300 participants through March 2022.",
        }
    ]
    with candidates_path.open("w", encoding="utf-8") as handle:
        for row in candidate_rows:
            handle.write(json.dumps(row) + "\n")

    output_path = tmp_path / "predictions.jsonl"
    predict_report = predict_dataset(model_path=model_path, candidates_path=candidates_path, output_path=output_path)
    assert predict_report["status"] == "success"

    predictions = load_jsonl(output_path)
    assert len(predictions) == 1
    assert predictions[0]["primary_id"] == 100
    assert "prediction_status" in predictions[0]
    if predictions[0]["prediction_status"] == "predicted":
        payload = predictions[0]["normalized_payload"]
        assert payload is not None
        if "revised_review_type" in payload:
            assert "systematic_review" in payload["revised_review_type"]
        assert payload.get("num_studies") == "6"
        assert payload.get("num_participants") == "300"
        assert payload.get("date_of_last_lit") == "2022-03"
