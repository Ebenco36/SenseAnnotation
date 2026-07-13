import importlib.util
from pathlib import Path

import pytest

pytest.skip(
    "Legacy document-backed draft generation script imports removed OGMRA/heterogeneous modules; "
    "production annotation now uses the active VaxScope service path.",
    allow_module_level=True,
)


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_document_backed_draft_annotations.py"
SPEC = importlib.util.spec_from_file_location("generate_document_backed_draft_annotations", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class _Args:
    single_label_auto_threshold = 0.9
    multilabel_micro_auto_threshold = 0.85
    multilabel_macro_auto_threshold = 0.6
    extraction_auto_threshold = 0.8


def test_build_draft_row_marks_only_strong_fields_as_auto_trusted():
    candidate = {
        "_original_row": {"x": "1", "doi": "10.1000/a"},
        "metadata": {"text_source": "cached_pdf", "input_text_mode": "hybrid_review_focused"},
    }
    prediction = {
        "prediction_status": "predicted",
        "overall_confidence": 0.91,
        "normalized_payload": {
            "disease": "covid_19",
            "revised_review_type": ["systematic_review", "meta_analysis"],
            "revised_population": ["adults"],
            "num_studies": "12",
        },
        "labels": [
            {"task_name": "disease", "label_confidence": 0.93},
            {"task_name": "revised_review_type", "label_confidence": 0.95},
            {"task_name": "revised_population", "label_confidence": 0.62},
        ],
        "raw_payload": {
            "task_outputs": [
                {"task_name": "num_studies", "status": "predicted", "confidence": 0.76},
            ]
        },
    }
    manifest = {
        "reports": {
            "ogmra_default": {
                "metrics": {
                    "by_task": {
                        "disease": {"status": "trained", "accuracy": 1.0, "macro_f1": 1.0},
                        "revised_review_type": {"status": "trained", "micro_f1": 1.0, "macro_f1": 1.0},
                        "revised_population": {"status": "trained", "micro_f1": 0.52, "macro_f1": 0.21},
                        "num_studies": {"status": "rule_evaluated", "exact_match": 0.25},
                    }
                }
            }
        }
    }

    row = MODULE._build_draft_row(candidate, prediction, manifest, "ogmra_default", _Args())

    assert row["disease"] == "covid_19"
    assert row["review_type"] == "systematic_review, meta_analysis"
    assert row["population"] == "adults"
    assert row["num_studies"] == "12"
    assert row["disease__auto_trust"] == "yes"
    assert row["revised_review_type__auto_trust"] == "yes"
    assert row["revised_population__auto_trust"] == "no"
    assert row["num_studies__auto_trust"] == "no"
    assert "revised_population" in row["review_required_fields"]
    assert row["record_recommendation"] == "review_required"
