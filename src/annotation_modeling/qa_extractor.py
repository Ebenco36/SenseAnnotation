"""
qa_extractor.py
───────────────
Hybrid QA + regex extractor for numeric fields in systematic review abstracts.

Uses deepset/roberta-base-squad2 (same as VaxScope) as the primary extraction
method, with rule-based regex patterns as fallback/override for robustness.

Fields extracted:
  - num_studies        (integer: number of included studies)
  - num_participants   (integer: total participants across all studies)
  - date_of_last_lit   (string: last literature search date)
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

# ── Constants ─────────────────────────────────────────────────────────────────

QA_MODEL_NAME     = "deepset/roberta-base-squad2"
QA_SCORE_THRESHOLD = 0.02       # minimum QA confidence to accept an answer
MAX_CONTEXT_CHARS  = 20_000     # truncate full text to this length for QA

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50,
}

MONTH_NAMES = (
    "January|February|March|April|May|June|July|August|"
    "September|October|November|December"
)

# ── QA questions ──────────────────────────────────────────────────────────────

_STUDY_QUESTIONS = [
    "How many studies were included in the review?",
    "How many studies were included?",
    "How many trials were included?",
    "What is the number of included studies?",
    "How many papers were included in this systematic review?",
]

_PARTICIPANT_QUESTIONS = [
    "How many participants were included in total?",
    "What is the total number of participants?",
    "How many patients were included across all studies?",
    "What was the total sample size?",
    "How many subjects were enrolled across all included studies?",
]

_DATE_QUESTIONS = [
    "When was the literature search last conducted?",
    "Until what date was the literature search conducted?",
    "What is the date of the last literature search?",
    "When was the last database search performed?",
    "What is the search date cutoff?",
]


# ── QA pipeline singleton ─────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_qa_pipeline():
    """Load the QA pipeline once and cache it."""
    try:
        from transformers import pipeline
        return pipeline(
            "question-answering",
            model=QA_MODEL_NAME,
            tokenizer=QA_MODEL_NAME,
        )
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(
            "QA pipeline unavailable (%s) — falling back to regex only.", exc
        )
        return None


# ── Regex helpers ─────────────────────────────────────────────────────────────

def _normalize_number(text: str) -> int | None:
    """Convert a string like '12', 'twelve', '1,234' → int."""
    text = text.strip().lower().replace(",", "").replace(".", "")
    if text.isdigit():
        return int(text)
    if text in WORD_NUMBERS:
        return WORD_NUMBERS[text]
    # Handle 'X million'
    m = re.match(r"(\d+(?:\.\d+)?)\s*million", text)
    if m:
        return int(float(m.group(1)) * 1_000_000)
    return None


def _regex_num_studies(text: str) -> int | None:
    patterns = [
        r"(?:included|eligible|selected|met inclusion)\s+(?:a\s+total\s+of\s+)?(\w+)\s+(?:studies|trials|articles|papers|reviews)",
        r"(\w+)\s+(?:studies|trials|articles|papers)\s+(?:were\s+)?included",
        r"(?:final|total)\s+(?:of\s+)?(\w+)\s+(?:studies|trials)",
        r"(\w+)\s+(?:randomised|randomized|controlled)\s+trials?\s+(?:were\s+)?included",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            val = _normalize_number(m.group(1))
            if val and 1 <= val <= 10_000:
                return val
    return None


def _regex_num_participants(text: str) -> int | None:
    patterns = [
        r"(\d[\d,]*(?:\.\d+)?)\s*(?:million\s+)?(?:participants|patients|subjects|individuals|person(?:-seasons)?|adults|women|children)",
        r"(?:total(?:\s+of)?|combined)\s+(\d[\d,]*)\s+(?:participants|patients|subjects)",
        r"(\d[\d,]*(?:\.\d+)?)\s*(?:million\s+)?(?:people|persons)\s+(?:were\s+)?(?:included|enrolled|studied)",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            raw = m.group(1).replace(",", "")
            try:
                val = int(float(raw))
            except ValueError:
                continue
            # Check for 'million' suffix
            if "million" in m.group(0).lower():
                val *= 1_000_000
            if val >= 50:
                return val
    return None


def _regex_date_of_last_lit(text: str) -> str | None:
    anchor = r"(?:search(?:ed)?(?:\s+until|\s+through|\s+up\s+to|\s+to)?|last\s+search(?:ed)?|databases?\s+search(?:ed)?(?:\s+on)?|literature\s+search(?:\s+was\s+conducted)?\s+(?:up\s+to|until|through|in))"
    date_pat = rf"(?:(\d{{1,2}})\s+)?({MONTH_NAMES})\s+(\d{{4}})|({MONTH_NAMES})\s+(\d{{4}})|(\d{{4}})"

    # Look for anchor + date
    combined = rf"{anchor}\s*:?\s*({date_pat})"
    m = re.search(combined, text, re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # Broader: any date near search-related language (within 80 chars)
    for anchor_m in re.finditer(anchor, text, re.IGNORECASE):
        window = text[anchor_m.start():anchor_m.end() + 80]
        dm = re.search(
            rf"(?:(\d{{1,2}})\s+)?({MONTH_NAMES})(?:\s+(\d{{1,2}}))?,?\s+(\d{{4}})|({MONTH_NAMES}),?\s+(\d{{4}})",
            window, re.IGNORECASE
        )
        if dm:
            return dm.group(0).strip()

    return None


# ── Public API ────────────────────────────────────────────────────────────────

def extract_numeric_fields(text: str, use_qa: bool = True) -> dict[str, Any]:
    """Extract num_studies, num_participants, date_of_last_lit from review text.

    Args:
        text:    Full text or abstract of the systematic review.
        use_qa:  Whether to use the QA pipeline (requires transformers).

    Returns dict with keys: num_studies, num_participants, date_of_last_lit.
    Values are int | str | None.
    """
    context = text[:MAX_CONTEXT_CHARS]

    result: dict[str, Any] = {
        "num_studies":      None,
        "num_participants": None,
        "date_of_last_lit": None,
    }

    # ── QA pass ───────────────────────────────────────────────────────────────
    if use_qa:
        qa = _get_qa_pipeline()
        if qa is not None:
            # num_studies
            best_score, best_answer = 0.0, None
            for q in _STUDY_QUESTIONS:
                try:
                    r = qa(question=q, context=context)
                    if r["score"] > best_score:
                        best_score, best_answer = r["score"], r["answer"]
                except Exception:
                    pass
            if best_score >= QA_SCORE_THRESHOLD and best_answer:
                val = _normalize_number(re.sub(r"[^\d\w\s]", "", best_answer))
                if val and 1 <= val <= 10_000:
                    result["num_studies"] = val

            # num_participants
            best_score, best_answer = 0.0, None
            for q in _PARTICIPANT_QUESTIONS:
                try:
                    r = qa(question=q, context=context)
                    if r["score"] > best_score:
                        best_score, best_answer = r["score"], r["answer"]
                except Exception:
                    pass
            if best_score >= QA_SCORE_THRESHOLD and best_answer:
                raw = re.sub(r"[^\d,. ]", "", best_answer).strip()
                try:
                    val = int(float(raw.replace(",", "")))
                    if "million" in best_answer.lower():
                        val *= 1_000_000
                    if val >= 50:
                        result["num_participants"] = val
                except (ValueError, TypeError):
                    pass

            # date_of_last_lit
            best_score, best_answer = 0.0, None
            for q in _DATE_QUESTIONS:
                try:
                    r = qa(question=q, context=context)
                    if r["score"] > best_score:
                        best_score, best_answer = r["score"], r["answer"]
                except Exception:
                    pass
            if best_score >= QA_SCORE_THRESHOLD and best_answer:
                result["date_of_last_lit"] = best_answer.strip()

    # ── Regex fallback / override ─────────────────────────────────────────────
    if result["num_studies"] is None:
        result["num_studies"] = _regex_num_studies(context)

    if result["num_participants"] is None:
        result["num_participants"] = _regex_num_participants(context)

    if result["date_of_last_lit"] is None:
        result["date_of_last_lit"] = _regex_date_of_last_lit(context)

    return result
