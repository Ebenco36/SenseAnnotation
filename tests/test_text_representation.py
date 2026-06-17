import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.text_representation import build_input_text, infer_text_source, resolve_input_text_mode


def test_build_input_text_auto_uses_salient_full_text_snippets():
    text_row = {
        "title": "Vaccine effectiveness review",
        "abstract": "This review summarizes safety and effectiveness evidence.",
        "text": (
            "Appendix table of contents and publisher boilerplate. "
            "We included 42 studies across multiple countries. "
            "The review covered 15,000 participants and 2,100 pediatric cases. "
            "Databases were searched through March 2024. "
            "This section repeats that safety and effectiveness were the main outcomes."
        ),
        "text_source": "cached_pdf",
    }

    built = build_input_text(
        text_row,
        text_mode="auto",
        max_chars=900,
        max_evidence_snippets=4,
    )

    assert "Title: Vaccine effectiveness review" in built
    assert "Abstract: This review summarizes safety and effectiveness evidence." in built
    assert "Key Evidence Snippets:" in built
    assert "included 42 studies" in built
    assert "15,000 participants" in built
    assert "searched through March 2024" in built
    assert resolve_input_text_mode(text_row, "auto") == "hybrid_review_focused"
    assert infer_text_source(text_row) == "cached_pdf"


def test_build_input_text_title_abstract_mode_ignores_resolved_text():
    text_row = {
        "title": "Paper title",
        "abstract": "Short abstract.",
        "text": "We included 99 studies and searched through January 2025.",
    }

    built = build_input_text(
        text_row,
        text_mode="title_abstract",
        max_chars=300,
        max_evidence_snippets=3,
    )

    assert "Title: Paper title" in built
    assert "Abstract: Short abstract." in built
    assert "99 studies" not in built
    assert resolve_input_text_mode(text_row, "title_abstract") == "title_abstract"
