import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.amstar2 import assess_amstar2
from annotation_modeling.model_registry import AnnotationResult


def test_amstar2_assessment_returns_contract_payload():
    assessment = assess_amstar2(
        title="Systematic review of influenza vaccine safety",
        abstract=(
            "Methods: We searched MEDLINE, EMBASE, and Cochrane from January 2000 "
            "to December 2021. The protocol was registered in PROSPERO CRD42012345678. "
            "Two reviewers independently screened studies and extracted data. Risk of "
            "bias, heterogeneity, publication bias, conflicts of interest, and funding "
            "sources were assessed."
        ),
    )
    payload = assessment.to_payload()

    assert payload["overall_rating"] in {"High", "Moderate", "Low", "Critically Low"}
    assert payload["items"]["Item 1 - PICO Components Present"] in {"Yes", "No"}
    assert "Item 4 - Comprehensive Literature Search" in payload["items"]
    assert "Did the authors search at least 2 databases?" in payload["item4_details"]


def test_annotation_result_accepts_amstar2_payload():
    payload = {
        "overall_rating": "Moderate",
        "items": {"Item 1 - PICO Components Present": "Yes"},
    }
    result = AnnotationResult(
        model_name="vaxscope",
        disease="influenza",
        amstar2=payload,
        amstar2_overall_rating="Moderate",
    )

    assert result.amstar2 == payload
    assert result.amstar2_overall_rating == "Moderate"
