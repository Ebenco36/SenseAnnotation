from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime


# ── Word-number parsing ──────────────────────────────────────────────────────
# Simple single-word lookup (fast path) plus a compound parser below for
# "forty-two", "one hundred and fifty", "two thousand three hundred ten", etc.

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}

WORD_NUMBERS = {**_ONES, **_TENS}

_APPROXIMATION_PREFIX = re.compile(
    r"^(?:approximately|approx\.?|about|around|roughly|nearly|over|more than|up to|at least|~)\s*",
    re.IGNORECASE,
)

# A bounded sequence of recognized number-words ("forty-two", "one hundred
# and fifty") for use INSIDE candidate-capture regexes below. This must never
# be a generic [A-Za-z...]+ class — that would happily swallow any preceding
# prose ("comprising a total of one hundred and fifty" captured whole, then
# failing to normalize at all since "comprising"/"a"/"total"/"of" aren't
# number-words) since there's no anchor stopping it from matching backward
# into the sentence. Restricting the class to only known number-words means
# the match can only start where a real number-word sequence starts.
_NUMBER_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million)"
)
_WORD_NUMBER_SEQUENCE = rf"{_NUMBER_WORD}(?:[\s-]+(?:and\s+)?{_NUMBER_WORD})*"
NUMBER_CAPTURE_GROUP = rf"(?:[0-9][0-9,\s]*|{_WORD_NUMBER_SEQUENCE})"


def _parse_compound_word_number(text: str) -> int | None:
    """Parses compound English word-numbers: 'forty-two', 'one hundred and
    fifty', 'two thousand three hundred ten'. Returns None if any token is
    unrecognized (so callers can fall back to digit parsing)."""
    cleaned = re.sub(r"[-,]", " ", text.strip().lower())
    tokens = [t for t in re.split(r"\s+and\s+|\s+", cleaned) if t]
    if not tokens:
        return None
    total = 0
    current = 0
    matched_any = False
    for token in tokens:
        if token in _ONES:
            current += _ONES[token]
            matched_any = True
        elif token in _TENS:
            current += _TENS[token]
            matched_any = True
        elif token in _SCALES:
            scale = _SCALES[token]
            current = (current or 1) * scale
            if scale >= 1000:
                total += current
                current = 0
            matched_any = True
        else:
            return None
    total += current
    return total if matched_any else None


# ── Date pattern matching ─────────────────────────────────────────────────────
# Full names AND abbreviations must both be in the SEARCH pattern — the old
# pattern only listed full month names, so "Jan 2020" was never even located
# in the text even though the normalizer below could parse it once handed it.

MONTH_FULL = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
MONTH_ABBR = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?"
MONTH_PATTERN = rf"(?:{MONTH_FULL}|{MONTH_ABBR})"
SEASON_PATTERN = r"(?:Spring|Summer|Fall|Autumn|Winter)"

RAW_DATE_PATTERN = (
    rf"(?:"
    rf"\d{{4}}-\d{{1,2}}-\d{{1,2}}|"                                   # ISO: 2020-05-15
    rf"\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}|"                         # numeric: 15/05/2020, 5-15-20
    rf"\d{{1,2}}(?:st|nd|rd|th)?(?:\s+of)?\s+{MONTH_PATTERN}\.?,?\s+\d{{4}}|"  # 15th of May, 2020
    rf"{MONTH_PATTERN}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|"    # May 15, 2020 / Jan. 15, 2020
    rf"{MONTH_PATTERN}\.?[,/-]?\s*\d{{4}}|"                            # May 2020 / Jan. 2020
    rf"{SEASON_PATTERN}\s+\d{{4}}|"                                     # Spring 2020
    rf"Q[1-4]\s+\d{{4}}|"                                                # Q1 2020
    rf"\d{{4}}"                                                          # bare year (lowest priority — listed last)
    rf")"
)

_SEASON_END_MONTH = {"spring": 5, "summer": 8, "fall": 11, "autumn": 11, "winter": 2}
_QUARTER_END_MONTH = {"1": 3, "2": 6, "3": 9, "4": 12}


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
        # Deliberately excludes generic range connectors ("between", "from",
        # "through", "until", "up to") — those describe date-RANGE syntax,
        # not literature-search semantics, and would otherwise also gate in
        # unrelated date ranges like a review's conduct/registration period
        # ("the study was carried out between September 2022 and April
        # 2023"). They remain useful as in-sentence positional signal (see
        # the context_bonus regex checks in _date_candidates_from_segment)
        # but must never be the *sole* reason a sentence qualifies.
        anchors=(
            "search", "searched", "literature", "database", "databases", "medline", "pubmed", "embase",
            "scopus", "proquest", "google scholar", "science direct", "web of science", "cochrane",
            "inception", "published", "archived", "eligible", "included",
        ),
    ),
}


def _normalize_number_token(token: str | None) -> str | None:
    text = (token or "").strip()
    if not text:
        return None
    text = _APPROXIMATION_PREFIX.sub("", text).strip()
    if not text:
        return None
    compact = re.sub(r"[,\s]", "", text)
    lowered = compact.lower()
    if lowered in WORD_NUMBERS:
        return str(WORD_NUMBERS[lowered])
    if compact.isdigit():
        return str(int(compact))
    # Compound word-numbers ("forty-two", "one hundred and fifty") need the
    # original spacing/hyphens preserved for tokenizing, so re-parse `text`
    # (not the whitespace-stripped `compact`) here.
    word_value = _parse_compound_word_number(text)
    if word_value is not None:
        return str(word_value)
    return None


def normalize_num_studies(value: str | None) -> str | None:
    return _normalize_number_token(value)


def normalize_num_participants(value: str | None) -> str | None:
    return _normalize_number_token(value)


def _pivot_two_digit_year(year: int) -> int:
    # Standard pivot: 00-49 -> 2000s, 50-99 -> 1900s.
    return 2000 + year if year <= 49 else 1900 + year


def _try_numeric_slash_date(cleaned: str) -> str | None:
    """
    Handles 'DD/MM/YYYY', 'MM/DD/YYYY', 'DD-MM-YY', etc. Numeric dates are
    inherently ambiguous between day-first and month-first conventions; this
    tries day-first first (the more common convention in international
    systematic-review literature), falling back to month-first only when
    day-first is not a valid calendar date.
    """
    match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})", cleaned)
    if not match:
        return None
    first, second, year_str = match.groups()
    year = int(year_str) if len(year_str) == 4 else _pivot_two_digit_year(int(year_str))
    for day, month in ((int(first), int(second)), (int(second), int(first))):
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def normalize_date_of_last_lit(value: str | None) -> str | None:
    raw = (value or "").strip()
    if not raw:
        return None

    # ISO format is already unambiguous — validate and pass through.
    iso_match = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", raw)
    if iso_match:
        year, month, day = (int(part) for part in iso_match.groups())
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            pass

    numeric_slash = _try_numeric_slash_date(raw)
    if numeric_slash:
        return numeric_slash

    season_match = re.fullmatch(rf"{SEASON_PATTERN}\s+(\d{{4}})", raw, flags=re.IGNORECASE)
    if season_match:
        year = int(season_match.group(1))
        month = _SEASON_END_MONTH.get(raw.split()[0].lower(), 12)
        return f"{year:04d}-{month:02d}"

    quarter_match = re.fullmatch(r"Q([1-4])\s+(\d{4})", raw, flags=re.IGNORECASE)
    if quarter_match:
        quarter, year = quarter_match.groups()
        return f"{int(year):04d}-{_QUARTER_END_MONTH[quarter]:02d}"

    cleaned = raw.replace("1st", "1").replace("2nd", "2").replace("3rd", "3")
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bof\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace(",", " ").replace(".", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    for fmt in (
        "%d %B %Y",
        "%B %d %Y",
        "%B %Y",
        "%d %b %Y",
        "%b %d %Y",
        "%b %Y",
        "%Y",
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


_ABBREVIATIONS_NOT_SENTENCE_ENDS = (
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "et al", "approx", "fig", "vs", "no", "vol", "e.g", "i.e",
)
_DOT_PLACEHOLDER = "@@DOT@@"



def _split_evidence_units(text: str) -> list[str]:
    # A bare sentence-boundary regex treats "Jan. 2020" as two sentences
    # ("...in Jan." / "2020...") since it can't distinguish an abbreviation's
    # period from an end-of-sentence period. Protect known abbreviations by
    # swapping their period for a unique placeholder before splitting, then
    # restoring it afterward (a plain space would corrupt the segment, since
    # the segment has plenty of other spaces that must stay spaces).
    protected = text
    for abbr in _ABBREVIATIONS_NOT_SENTENCE_ENDS:
        protected = re.sub(
            rf"\b{re.escape(abbr)}\.", abbr + _DOT_PLACEHOLDER, protected, flags=re.IGNORECASE
        )
    raw_parts = re.split(r"[\n\r]+|(?<=[\.\?!;:])\s+", protected)
    parts = []
    for part in raw_parts:
        restored = part.replace(_DOT_PLACEHOLDER, ".")
        cleaned = re.sub(r"\s+", " ", restored).strip()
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
        (rf"(?:data|results|findings)\s+from\s+({NUMBER_CAPTURE_GROUP})\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 3.0),
        (rf"(?:extracted data from|identified|included|including|reviewed|analysed|analyzed|synthesi[sz]ed|catalogued|pooled)\s+(?:a total of\s+)?({NUMBER_CAPTURE_GROUP})\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 3.0),
        (rf"(?:systematic review|review|meta-analysis|meta analysis)\s+of\s+({NUMBER_CAPTURE_GROUP})\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 2.5),
        (rf"(?:overall,?\s+)?({NUMBER_CAPTURE_GROUP})\s+(?:studies|study|articles|abstracts|clinical trials|trials)\s+(?:were|was)\s+(?:included|identified|eligible|analyzed|analysed|catalogued)\b", 3.0),
        (rf"(?:a total of\s+)?({NUMBER_CAPTURE_GROUP})\s+(?:studies|study|articles|abstracts|clinical trials|trials)\s+containing\b", 3.0),
        (rf"\bin\s+({NUMBER_CAPTURE_GROUP})\s+published\s+studies\b", 2.75),
        (rf"(?:results?|findings?)\s+from\s+({NUMBER_CAPTURE_GROUP})\s+(?:published\s+)?articles\b", 2.75),
        (rf"\bfrom\s+({NUMBER_CAPTURE_GROUP})\s+(?:studies|study|articles|abstracts|clinical trials|trials)\b", 1.5),
        (rf"\b({NUMBER_CAPTURE_GROUP})\s+(?:published\s+)?studies\b", 1.0),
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
    # "N =" notation is always written with digits in practice, so it stays
    # digit-only. The prose patterns below also need a word-number variant —
    # "one hundred and fifty participants" never starts with a digit char, so
    # a digit-only capture group can never match it at all.
    patterns = [
        (r"\b[Nn]\s*=\s*([0-9][0-9,\s]*)\b", 3.5),
        (r"(?:a total of\s+)?([0-9][0-9,\s]*)\s+(?:participants|patients|subjects|individuals|people|vaccinees|women|men|adults|adolescents|children|females|males)\b", 3.0),
        (rf"(?:a total of\s+)?({NUMBER_CAPTURE_GROUP})\s+(?:participants|patients|subjects|individuals|people|vaccinees|women|men|adults|adolescents|children|females|males)\b", 2.5),
        (r"containing\s+([0-9][0-9,\s]*)\s+cases\b", 3.0),
        (rf"containing\s+({NUMBER_CAPTURE_GROUP})\s+cases\b", 2.5),
        (r"\b([0-9][0-9,\s]*)\s+(?:vaccinated\s+)?(?:females|children and adolescents|children|adolescents|adults|healthcare workers)\b", 2.0),
        (rf"\b({NUMBER_CAPTURE_GROUP})\s+(?:vaccinated\s+)?(?:females|children and adolescents|children|adolescents|adults|healthcare workers)\b", 1.5),
        (r"\bsample size\b.{0,40}?\b([0-9][0-9,\s]*)\b", 2.5),
        (rf"\bsample size\b.{0,40}?\b({NUMBER_CAPTURE_GROUP})\b", 2.0),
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
    review_range_signal = (
        re.search(r"\b(?:systematic review|meta-analysis|meta analysis|review)\b", segment, flags=re.IGNORECASE)
        and re.search(r"\b(?:through|until|up to|to)\s+" + RAW_DATE_PATTERN, segment, flags=re.IGNORECASE)
    )
    if base_anchor_score <= 0 and not review_range_signal:
        return candidates

    matches = list(re.finditer(RAW_DATE_PATTERN, segment, flags=re.IGNORECASE))
    for index, match in enumerate(matches):
        raw_value = match.group(0)
        normalized = normalize_date_of_last_lit(raw_value)
        if not normalized:
            continue
        context_window = segment[max(0, match.start() - 40) : match.start()].lower()
        forward_window = segment[match.end() : min(len(segment), match.end() + 40)].lower()
        context_bonus = 0.0
        if re.search(r"(through|until|up to|to)\s*$", context_window):
            context_bonus += 2.0
        if re.search(r"(?:between|from)\b", context_window) and re.search(r"^\s*(?:(?:and|to|through|until)\b|[-–—])", forward_window):
            context_bonus -= 0.75
        if re.search(r"(?:and|to|through|until|[-–—])\s*$", context_window):
            context_bonus += 2.25
        if "from inception" in context_window:
            context_bonus += 1.5
        if re.search(r"(published|archived|eligible|included)", context_window):
            context_bonus += 1.0
        if re.search(r"(searched|search|literature|database|databases|medline|pubmed|embase)", context_window):
            context_bonus += 1.0
        if review_range_signal and re.search(r"(through|until|up to|to)\s*$", context_window):
            context_bonus += 1.75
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
