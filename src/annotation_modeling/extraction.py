from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime


WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

MONTH_PATTERN = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
RAW_DATE_PATTERN = (
    rf"(?:\d{{1,2}}(?:st|nd|rd|th)?(?:\s+of)?\s+{MONTH_PATTERN},?\s+\d{{4}}|"
    rf"{MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|"
    rf"{MONTH_PATTERN},?\s+\d{{4}}|"
    rf"\d{{4}})"
)


@dataclass(frozen=True)
class QuestionGuide:
    task_name: str
    question: str
    anchors: tuple[str, ...]


@dataclass(frozen=True)
class CandidateAnswer:
    value: str
    score: float
    evidence: str


QUESTION_GUIDES = {
    "num_studies": QuestionGuide(
        task_name="num_studies",
        question="How many studies were included in the review?",
        anchors=("studies", "study", "review", "meta-analysis", "included", "results", "findings", "extracted", "identified"),
    ),
    "num_participants": QuestionGuide(
        task_name="num_participants",
        question="How many participants or cases were included in the review?",
        anchors=("participants", "patients", "subjects", "cases", "included", "results", "meta-analysis", "review", "sample", "n ="),
    ),
    "date_of_last_lit": QuestionGuide(
        task_name="date_of_last_lit",
        question="What was the date of the last literature search?",
        anchors=("search", "searched", "literature", "database", "databases", "medline", "pubmed", "embase", "through", "until", "up to", "inception"),
    ),
}


def _normalize_number_token(token: str | None) -> str | None:
    text = (token or "").strip()
    if not text:
        return None
    compact = re.sub(r"[,\s]", "", text)
    lowered = compact.lower()
    if lowered in WORD_NUMBERS:
        return str(WORD_NUMBERS[lowered])
    if compact.isdigit():
        return str(int(compact))
    return None


def normalize_num_studies(value: str | None) -> str | None:
    return _normalize_number_token(value)


def normalize_num_participants(value: str | None) -> str | None:
    return _normalize_number_token(value)


def normalize_date_of_last_lit(value: str | None) -> str | None:
    raw = (value or "").strip()
    if not raw:
        return None
    cleaned = raw.replace("1st", "1").replace("2nd", "2").replace("3rd", "3")
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bof\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace(",", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    for fmt in (
        "%d %B %Y",
        "%B %d %Y",
        "%B %Y",
        "%d %b %Y",
        "%b %d %Y",
        "%b %Y",
        "%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
    ):
        try:
            parsed = datetime.strptime(cleaned, fmt)
            if fmt == "%Y":
                return parsed.strftime("%Y")
            if "%d" in fmt:
                return parsed.strftime("%Y-%m-%d")
            return parsed.strftime("%Y-%m")
        except ValueError:
            continue
    return cleaned


def _split_evidence_units(text: str) -> list[str]:
    raw_parts = re.split(r"[\n\r]+|(?<=[\.\?!;:])\s+", text)
    parts = []
    for part in raw_parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            parts.append(cleaned)
    return parts


def _anchor_score(segment: str, guide: QuestionGuide) -> float:
    lowered = segment.lower()
    score = 0.0
    for anchor in guide.anchors:
        if anchor.lower() in lowered:
            score += 1.0
    return score


def _numeric_value(token: str) -> int | None:
    normalized = _normalize_number_token(token)
    if normalized is None:
        return None
    try:
        return int(normalized)
    except ValueError:
        return None


def _build_numeric_candidate(value: str, segment: str, guide: QuestionGuide, context_bonus: float = 0.0) -> CandidateAnswer | None:
    normalized = _normalize_number_token(value)
    if normalized is None:
        return None
    score = _anchor_score(segment, guide) + context_bonus
    number = int(normalized)
    if number >= 1000:
        score += 0.25
    return CandidateAnswer(value=normalized, score=score, evidence=segment)


def _select_best_numeric(candidates: list[CandidateAnswer]) -> str | None:
    if not candidates:
        return None
    ranked = sorted(
        candidates,
        key=lambda item: (item.score, _numeric_value(item.value) or -1),
        reverse=True,
    )
    return ranked[0].value


def _build_date_candidate(value: str, segment: str, guide: QuestionGuide, context_bonus: float = 0.0) -> CandidateAnswer | None:
    normalized = normalize_date_of_last_lit(value)
    if not normalized:
        return None
    score = _anchor_score(segment, guide) + context_bonus
    if re.search(r"\d{4}-\d{2}-\d{2}", normalized):
        score += 0.5
    elif re.search(r"\d{4}-\d{2}", normalized):
        score += 0.25
    return CandidateAnswer(value=normalized, score=score, evidence=segment)


def _select_best_date(candidates: list[CandidateAnswer]) -> str | None:
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda item: item.score, reverse=True)
    return ranked[0].value


def _study_candidates_from_segment(segment: str) -> list[CandidateAnswer]:
    guide = QUESTION_GUIDES["num_studies"]
    patterns = [
        (r"(?:data|results|findings)\s+from\s+([A-Za-z0-9,\s]+?)\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 3.0),
        (r"(?:extracted data from|identified|included|including|reviewed|analysed|analyzed|synthesi[sz]ed|catalogued|pooled)\s+(?:a total of\s+)?([A-Za-z0-9,\s]+?)\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 3.0),
        (r"(?:systematic review|review|meta-analysis|meta analysis)\s+of\s+([A-Za-z0-9,\s]+?)\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 2.5),
        (r"(?:overall,?\s+)?([A-Za-z0-9,\s]+?)\s+(?:studies|study|articles|abstracts|clinical trials|trials)\s+(?:were|was)\s+(?:included|identified|eligible|analyzed|analysed|catalogued)\b", 3.0),
        (r"(?:a total of\s+)?([A-Za-z0-9,\s]+?)\s+(?:studies|study|articles|abstracts|clinical trials|trials)\s+containing\b", 3.0),
        (r"\bin\s+([A-Za-z0-9,\s]+?)\s+published\s+studies\b", 2.75),
        (r"(?:results?|findings?)\s+from\s+([A-Za-z0-9,\s]+?)\s+(?:published\s+)?articles\b", 2.75),
        (r"\bfrom\s+([A-Za-z0-9,\s]+?)\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 1.5),
        (r"\b([A-Za-z0-9,\s]+?)\s+(?:published\s+)?studies\b", 1.0),
    ]
    candidates = []
    for pattern, bonus in patterns:
        for match in re.finditer(pattern, segment, flags=re.IGNORECASE):
            candidate = _build_numeric_candidate(match.group(1), segment, guide, context_bonus=bonus)
            if candidate:
                candidates.append(candidate)
    return candidates


def _participant_candidates_from_segment(segment: str) -> list[CandidateAnswer]:
    guide = QUESTION_GUIDES["num_participants"]
    patterns = [
        (r"\b[Nn]\s*=\s*([0-9][0-9,\s]*)\b", 3.5),
        (r"(?:a total of\s+)?([0-9][0-9,\s]*)\s+(?:participants|patients|subjects|individuals|people|vaccinees|women|men|adults|adolescents|children|females|males)\b", 3.0),
        (r"containing\s+([0-9][0-9,\s]*)\s+cases\b", 3.0),
        (r"\b([0-9][0-9,\s]*)\s+(?:vaccinated\s+)?(?:females|children and adolescents|children|adolescents|adults|healthcare workers)\b", 2.0),
        (r"\bsample size\b.{0,40}?\b([0-9][0-9,\s]*)\b", 2.5),
    ]
    candidates = []
    for pattern, bonus in patterns:
        for match in re.finditer(pattern, segment, flags=re.IGNORECASE):
            candidate = _build_numeric_candidate(match.group(1), segment, guide, context_bonus=bonus)
            if candidate:
                candidates.append(candidate)
    return candidates


def _date_candidates_from_segment(segment: str) -> list[CandidateAnswer]:
    guide = QUESTION_GUIDES["date_of_last_lit"]
    candidates = []
    base_anchor_score = _anchor_score(segment, guide)
    if base_anchor_score <= 0:
        return candidates

    matches = list(re.finditer(RAW_DATE_PATTERN, segment, flags=re.IGNORECASE))
    for index, match in enumerate(matches):
        raw_value = match.group(0)
        normalized = normalize_date_of_last_lit(raw_value)
        if not normalized:
            continue
        context_window = segment[max(0, match.start() - 40) : match.start()].lower()
        context_bonus = 0.0
        if re.search(r"(through|until|up to|to)\s*$", context_window):
            context_bonus += 2.0
        if "from inception" in context_window:
            context_bonus += 1.5
        if re.search(r"(searched|search|literature|database|databases|medline|pubmed|embase)", context_window):
            context_bonus += 1.0
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", normalized):
            context_bonus += 0.5
        elif re.fullmatch(r"\d{4}-\d{2}", normalized):
            context_bonus += 0.25
        context_bonus += index * 0.05
        candidate = _build_date_candidate(raw_value, segment, guide, context_bonus=context_bonus)
        if candidate:
            candidates.append(candidate)
    return candidates


def _extract_with_question_guidance(text: str, task_name: str) -> str | None:
    segments = _split_evidence_units(text)
    if not segments:
        return None

    if task_name == "num_studies":
        candidates = [candidate for segment in segments for candidate in _study_candidates_from_segment(segment)]
        return _select_best_numeric(candidates)

    if task_name == "num_participants":
        candidates = [candidate for segment in segments for candidate in _participant_candidates_from_segment(segment)]
        return _select_best_numeric(candidates)

    if task_name == "date_of_last_lit":
        candidates = [candidate for segment in segments for candidate in _date_candidates_from_segment(segment)]
        return _select_best_date(candidates)

    return None


def extract_num_studies(text: str) -> str | None:
    return _extract_with_question_guidance(text, "num_studies")


def extract_num_participants(text: str) -> str | None:
    return _extract_with_question_guidance(text, "num_participants")


def extract_date_of_last_lit(text: str) -> str | None:
    return _extract_with_question_guidance(text, "date_of_last_lit")


def extract_structured_fields(text: str) -> dict[str, str | None]:
    return {
        "num_studies": extract_num_studies(text),
        "num_participants": extract_num_participants(text),
        "date_of_last_lit": extract_date_of_last_lit(text),
    }


def _extract_best_candidate_scored(text: str, task_name: str) -> tuple[str | None, float]:
    """Return the top candidate's (value, anchor_score) for external arbitration.

    Unlike extract_structured_fields, this exposes the raw pattern+anchor score
    so the caller can make confidence-weighted decisions.
    """
    segments = _split_evidence_units(text)
    if not segments:
        return None, 0.0

    if task_name == "num_studies":
        candidates = [c for seg in segments for c in _study_candidates_from_segment(seg)]
        if not candidates:
            return None, 0.0
        best = max(candidates, key=lambda c: (c.score, _numeric_value(c.value) or -1))
        return best.value, best.score

    if task_name == "num_participants":
        candidates = [c for seg in segments for c in _participant_candidates_from_segment(seg)]
        if not candidates:
            return None, 0.0
        best = max(candidates, key=lambda c: (c.score, _numeric_value(c.value) or -1))
        return best.value, best.score

    if task_name == "date_of_last_lit":
        candidates = [c for seg in segments for c in _date_candidates_from_segment(seg)]
        if not candidates:
            return None, 0.0
        best = max(candidates, key=lambda c: c.score)
        return best.value, best.score

    return None, 0.0
