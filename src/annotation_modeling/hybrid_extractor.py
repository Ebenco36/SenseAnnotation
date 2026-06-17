"""
hybrid_extractor.py
═══════════════════
Production hybrid extraction: regex (extraction.py) + RoBERTa-SQuAD2 QA with
calibrated confidence arbitration.

Arbitration table
─────────────────
  both agree                → max(regex_conf, qa_score) + 0.15 agreement bonus
  QA only (regex missed)    → qa_score, floored at 0.55
  regex only (QA missed)    → regex_conf, floored at 0.45
  disagree, qa_score ≥ 0.50 → QA wins at qa_score
  disagree, qa_score < 0.50 → regex wins at regex_conf × 0.85
  both failed               → None, 0.0

Context windowing
─────────────────
QA is given only the top 5 anchor-relevant sentences (≤ 1 500 chars) rather
than the raw full text.  This keeps input within 512 tokens and dramatically
improves answer precision vs. the naive 20 000-char truncation.

QA threshold: 0.20 minimum — filters the noise that the old 0.02 threshold let through.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache

from annotation_modeling.extraction import (
    QUESTION_GUIDES,
    _extract_best_candidate_scored,
    _split_evidence_units,
    normalize_date_of_last_lit,
)

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

QA_MODEL_NAME         = "deepset/roberta-base-squad2"
QA_MIN_SCORE          = 0.20    # discard QA answers below this
QA_TRUST_THRESHOLD    = 0.50    # QA overrides regex when they disagree iff score ≥ this
MAX_CONTEXT_CHARS     = 1_500   # character budget for focused context window
MAX_CONTEXT_SENTENCES = 5       # top N anchor-relevant sentences

_FIELDS = ("num_studies", "num_participants", "date_of_last_lit")

# Best single question per field — empirically the most likely to produce the
# correct span in systematic-review abstracts.
_QUESTIONS = {
    "num_studies":       "How many studies were included in this systematic review?",
    "num_participants":  "How many participants or patients were included in total?",
    "date_of_last_lit":  "Until what date was the literature search conducted?",
}


# ── Return type ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ExtractionResult:
    value:      str | None
    confidence: float
    method:     str    # "qa+regex_agree" | "qa" | "regex" | "none"
    evidence:   str    # the winning answer span (empty if none)


# ── QA pipeline singleton ─────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _qa_pipeline():
    try:
        from transformers import pipeline
        qa = pipeline("question-answering", model=QA_MODEL_NAME, tokenizer=QA_MODEL_NAME)
        logger.info("Hybrid extractor: QA pipeline loaded (%s).", QA_MODEL_NAME)
        return qa
    except Exception as exc:
        logger.warning("QA pipeline unavailable — regex-only fallback. Cause: %s", exc)
        return None


# ── Context windowing ─────────────────────────────────────────────────────────

def _focused_context(text: str, task_name: str) -> str:
    """Extract the most anchor-relevant sentences for a given field."""
    guide = QUESTION_GUIDES[task_name]
    anchors = [a.lower() for a in guide.anchors]

    sentences = _split_evidence_units(text)
    if not sentences:
        return text[:MAX_CONTEXT_CHARS]

    def _score(s: str) -> int:
        lower = s.lower()
        return sum(1 for a in anchors if a in lower)

    indexed = [(i, _score(s), s) for i, s in enumerate(sentences)]
    qualifying = sorted(
        [(i, sc, s) for i, sc, s in indexed if sc > 0],
        key=lambda t: t[1],
        reverse=True,
    )[:MAX_CONTEXT_SENTENCES]

    if not qualifying:
        return text[:MAX_CONTEXT_CHARS]

    selected = [s for _, _, s in sorted(qualifying, key=lambda t: t[0])]
    return " ".join(selected)[:MAX_CONTEXT_CHARS]


# ── QA helpers ────────────────────────────────────────────────────────────────

def _run_qa(qa, question: str, context: str) -> tuple[str, float]:
    if not context or qa is None:
        return "", 0.0
    try:
        r = qa(question=question, context=context)
        return r["answer"].strip(), float(r["score"])
    except Exception as exc:
        logger.debug("QA call failed: %s", exc)
        return "", 0.0


def _parse_numeric(answer: str, allow_million: bool = False) -> int | None:
    if allow_million:
        m = re.search(r"(\d[\d,.]*)\s*million", answer, re.IGNORECASE)
        if m:
            try:
                return int(float(m.group(1).replace(",", "")) * 1_000_000)
            except ValueError:
                pass
    clean = re.sub(r"[,\s]", "", answer)
    m = re.search(r"\d+", clean)
    if m:
        try:
            return int(m.group(0))
        except ValueError:
            pass
    return None


# ── Confidence mapping ────────────────────────────────────────────────────────

def _regex_conf(raw_score: float) -> float:
    """Map extraction.py anchor+pattern score to a calibrated [0,1] confidence."""
    if raw_score >= 5.0: return 0.90
    if raw_score >= 3.5: return 0.82
    if raw_score >= 2.5: return 0.72
    if raw_score >= 1.5: return 0.60
    if raw_score >= 0.5: return 0.48
    return 0.38


# ── Value agreement check ─────────────────────────────────────────────────────

def _values_agree(v1: str | None, v2: str | None, task_name: str) -> bool:
    if v1 is None or v2 is None:
        return False
    if task_name in ("num_studies", "num_participants"):
        try:
            return int(v1) == int(v2)
        except (ValueError, TypeError):
            return v1.strip() == v2.strip()
    if task_name == "date_of_last_lit":
        # Consider it agreement when both sources share the same year
        y1 = re.search(r"\d{4}", v1)
        y2 = re.search(r"\d{4}", v2)
        return bool(y1 and y2 and y1.group() == y2.group())
    return v1.strip() == v2.strip()


# ── Per-field QA extraction ───────────────────────────────────────────────────

def _qa_num_studies(context: str, qa) -> tuple[str | None, float]:
    answer, score = _run_qa(qa, _QUESTIONS["num_studies"], context)
    if not answer or score < QA_MIN_SCORE:
        return None, 0.0
    val = _parse_numeric(answer)
    if val is None or not (1 <= val <= 10_000):
        return None, 0.0
    return str(val), score


def _qa_num_participants(context: str, qa) -> tuple[str | None, float]:
    answer, score = _run_qa(qa, _QUESTIONS["num_participants"], context)
    if not answer or score < QA_MIN_SCORE:
        return None, 0.0
    val = _parse_numeric(answer, allow_million=True)
    if val is None or val < 50:
        return None, 0.0
    return str(val), score


def _qa_date(context: str, qa) -> tuple[str | None, float]:
    answer, score = _run_qa(qa, _QUESTIONS["date_of_last_lit"], context)
    if not answer or score < QA_MIN_SCORE:
        return None, 0.0
    normalized = normalize_date_of_last_lit(answer)
    if not normalized:
        return None, 0.0
    m = re.search(r"\d{4}", normalized)
    if not m or not (1980 <= int(m.group()) <= 2030):
        return None, 0.0
    return normalized, score


_QA_EXTRACTORS = {
    "num_studies":       _qa_num_studies,
    "num_participants":  _qa_num_participants,
    "date_of_last_lit":  _qa_date,
}


# ── Arbitration ───────────────────────────────────────────────────────────────

def _arbitrate(
    task_name: str,
    regex_val: str | None,
    regex_raw_score: float,
    qa_val: str | None,
    qa_score: float,
) -> ExtractionResult:
    regex_conf = _regex_conf(regex_raw_score) if regex_val is not None else 0.0
    qa_valid   = qa_val is not None and qa_score >= QA_MIN_SCORE

    # Both failed
    if not regex_val and not qa_valid:
        return ExtractionResult(value=None, confidence=0.0, method="none", evidence="")

    # Both succeeded
    if regex_val and qa_valid:
        if _values_agree(regex_val, qa_val, task_name):
            # Agreement bonus — prefer the more specific value
            value = qa_val if len(qa_val) >= len(regex_val) else regex_val
            conf  = min(max(regex_conf, qa_score) + 0.15, 0.97)
            return ExtractionResult(value=value, confidence=conf, method="qa+regex_agree", evidence=qa_val)
        # Disagreement — QA wins if it's confident enough
        if qa_score >= QA_TRUST_THRESHOLD:
            return ExtractionResult(value=qa_val, confidence=qa_score, method="qa", evidence=qa_val)
        return ExtractionResult(value=regex_val, confidence=regex_conf * 0.85, method="regex", evidence=regex_val)

    # QA only
    if qa_valid and not regex_val:
        return ExtractionResult(value=qa_val, confidence=max(qa_score, 0.55), method="qa", evidence=qa_val)

    # Regex only
    return ExtractionResult(value=regex_val, confidence=max(regex_conf, 0.45), method="regex", evidence=regex_val)


# ── Public API ────────────────────────────────────────────────────────────────

def hybrid_extract_field(text: str, task_name: str, use_qa: bool = True) -> ExtractionResult:
    """Extract a single field using regex + QA with confidence arbitration."""
    # Regex signal
    regex_val, regex_raw_score = _extract_best_candidate_scored(text, task_name)

    # QA signal
    qa_val, qa_score = None, 0.0
    if use_qa:
        qa = _qa_pipeline()
        if qa is not None:
            context = _focused_context(text, task_name)
            qa_val, qa_score = _QA_EXTRACTORS[task_name](context, qa)

    return _arbitrate(task_name, regex_val, regex_raw_score, qa_val, qa_score)


def hybrid_extract_all(text: str, use_qa: bool = True) -> dict[str, ExtractionResult]:
    """Extract all three fields from a single text pass.

    Returns a dict keyed by field name with ExtractionResult values.
    Each result carries .value (str|None), .confidence (float), .method (str),
    and .evidence (str) for traceability.
    """
    if not text or not text.strip():
        return {f: ExtractionResult(value=None, confidence=0.0, method="none", evidence="") for f in _FIELDS}

    # Load QA once for all three fields
    qa = _qa_pipeline() if use_qa else None

    results: dict[str, ExtractionResult] = {}
    for task_name in _FIELDS:
        regex_val, regex_raw_score = _extract_best_candidate_scored(text, task_name)
        qa_val, qa_score = None, 0.0
        if qa is not None:
            context = _focused_context(text, task_name)
            qa_val, qa_score = _QA_EXTRACTORS[task_name](context, qa)
        results[task_name] = _arbitrate(task_name, regex_val, regex_raw_score, qa_val, qa_score)

    return results
