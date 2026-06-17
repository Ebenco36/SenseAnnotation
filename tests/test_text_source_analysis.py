import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.text_source_analysis import analyze_text_source_coverage


def test_text_source_analysis_identifies_full_text_only_support():
    normalized_rows = [
        {
            "x": "1",
            "doi": "10.1000/a",
            "disease": "covid_19",
            "revised_population": "adults",
            "revised_topic": "safety",
            "revised_outcome": "hospitalization",
            "revised_study_type": "cohort",
            "revised_review_type": "systematic_review",
            "other_diseases": "",
            "num_studies": "12",
            "num_participants": "200",
            "date_of_last_lit": "2014-08-29",
        }
    ]
    text_index = {
        "10.1000/a": {
            "doi": "10.1000/a",
            "title": "COVID review",
            "abstract": "Systematic review of vaccine safety in adults.",
            "text": (
                "We included 12 studies in this review. "
                "The review covered 200 participants. "
                "Databases were searched through 29 August 2014. "
                "Hospitalization outcomes were assessed."
            ),
            "text_source": "cached_pdf",
        }
    }

    report = analyze_text_source_coverage(normalized_rows, text_index)

    assert report["rows_analyzed"] == 1
    assert report["task_summary"]["num_studies"]["full_text_only"] == 1
    assert report["task_summary"]["num_participants"]["full_text_only"] == 1
    assert report["task_summary"]["date_of_last_lit"]["full_text_only"] == 1
    assert report["task_summary"]["revised_outcome"]["full_text_only"] == 1
