from unittest.mock import patch

from annotation_modeling import hybrid_extractor


def _fake_qa_pipeline():
    """A QA stub that would change the answer if called — tests assert on
    whether it gets called at all, not on its actual output."""
    def _qa(question, context):
        return {"answer": "999", "score": 0.95}
    return _qa


def test_fallback_mode_skips_qa_when_regex_is_already_confident():
    # "extracted data from 57 studies" is a strong, specific regex pattern —
    # well above FALLBACK_REGEX_CONFIDENCE_THRESHOLD — so fallback mode should
    # never even load the QA pipeline.
    text = "We extracted data from 57 studies for this systematic review."
    with patch.object(hybrid_extractor, "_qa_pipeline") as mock_qa:
        mock_qa.return_value = _fake_qa_pipeline()
        result = hybrid_extractor.hybrid_extract_field(text, "num_studies", use_qa=True, qa_mode="fallback")
    mock_qa.assert_not_called()
    assert result.value == "57"
    assert result.method == "regex"


def test_fallback_mode_calls_qa_when_regex_finds_nothing():
    text = "This sentence has no extractable study count at all."
    with patch.object(hybrid_extractor, "_qa_pipeline") as mock_qa:
        mock_qa.return_value = _fake_qa_pipeline()
        result = hybrid_extractor.hybrid_extract_field(text, "num_studies", use_qa=True, qa_mode="fallback")
    mock_qa.assert_called_once()
    assert result.value == "999"
    assert result.method == "qa"


def test_always_mode_calls_qa_even_when_regex_is_confident():
    text = "We extracted data from 57 studies for this systematic review."
    with patch.object(hybrid_extractor, "_qa_pipeline") as mock_qa:
        mock_qa.return_value = _fake_qa_pipeline()
        hybrid_extractor.hybrid_extract_field(text, "num_studies", use_qa=True, qa_mode="always")
    mock_qa.assert_called_once()


def test_use_qa_false_never_calls_qa_regardless_of_mode():
    text = "This sentence has no extractable study count at all."
    with patch.object(hybrid_extractor, "_qa_pipeline") as mock_qa:
        mock_qa.return_value = _fake_qa_pipeline()
        result = hybrid_extractor.hybrid_extract_field(text, "num_studies", use_qa=False, qa_mode="always")
    mock_qa.assert_not_called()
    assert result.method in ("regex", "none")


def test_hybrid_extract_all_respects_fallback_mode_per_field():
    text = "We extracted data from 57 studies for this systematic review."
    with patch.object(hybrid_extractor, "_qa_pipeline") as mock_qa:
        mock_qa.return_value = _fake_qa_pipeline()
        results = hybrid_extractor.hybrid_extract_all(text, use_qa=True, qa_mode="fallback")
    # num_studies was confident via regex (skips QA); the other two fields
    # have no regex signal in this text at all (triggers QA fallback).
    assert results["num_studies"].method == "regex"
    assert mock_qa.call_count >= 1


def test_qa_answer_in_words_is_parsed_not_discarded():
    # Regression: the QA model answers using whatever words appear in the
    # source text — a span like "forty-two" has no digit characters, so the
    # old digit-only _parse_numeric() silently discarded a CORRECT, high-
    # confidence QA answer just because it was phrased in words.
    text = "This sentence has no extractable study count at all."

    def _qa(question, context):
        return {"answer": "forty-two", "score": 0.86}

    with patch.object(hybrid_extractor, "_qa_pipeline", return_value=_qa):
        result = hybrid_extractor.hybrid_extract_field(text, "num_studies", use_qa=True, qa_mode="fallback")
    assert result.value == "42"
    assert result.method == "qa"


def test_max_context_sentences_override_is_respected():
    # Admin-configurable context window: a caller passing max_context_sentences=1
    # should get a narrower context than the default of 5.
    text = (
        "The pooled analysis drew upon clinical data spanning one hundred and "
        "fifty distinct enrollees. A separate cohort of two hundred enrollees "
        "was tracked independently. Yet another group of enrollees, numbering "
        "three hundred, was added later."
    )
    wide = hybrid_extractor._focused_context(text, "num_participants", max_context_sentences=5)
    narrow = hybrid_extractor._focused_context(text, "num_participants", max_context_sentences=1)
    assert len(narrow) < len(wide)


def test_context_selection_does_not_steal_wrong_sentence_via_generic_anchor():
    # Regression: num_studies and num_participants share generic anchors
    # ("review", "included", "results") in their regex-scoring anchor lists.
    # Reusing that same list for QA context-window selection meant a
    # participants-relevant sentence using a less common word ("enrollees")
    # lost out to an unrelated studies-count sentence that happened to
    # contain "review" — so the QA model read the wrong part of the document
    # entirely. _focused_context now uses a narrower, purpose-built anchor
    # set for context selection specifically.
    text = (
        "The review synthesized evidence drawn from a broad collection of "
        "forty-two peer-reviewed publications. The pooled analysis drew "
        "upon clinical data spanning one hundred and fifty distinct enrollees."
    )
    context = hybrid_extractor._focused_context(text, "num_participants")
    assert "enrollees" in context
    assert "publications" not in context
