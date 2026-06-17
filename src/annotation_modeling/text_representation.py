from __future__ import annotations

import re
from typing import Any


TEXT_MODE_CHOICES = (
    "auto",
    "abstract_only",
    "body_only",
    "title_abstract",
    "resolved_text",
    "hybrid_review_focused",
)

# Section headers that mark the start of the paper body (post-abstract)
BODY_SECTION_HEADERS = (
    r"^\s*(?:\d+[\.\s]+)?introduction\b",
    r"^\s*(?:\d+[\.\s]+)?background\b",
    r"^\s*(?:\d+[\.\s]+)?methods?\b",
    r"^\s*(?:\d+[\.\s]+)?materials?\s+and\s+methods?\b",
    r"^\s*(?:\d+[\.\s]+)?study\s+design\b",
    r"^\s*keywords?\s*:",
    r"^\s*plain\s+language\s+summary\b",
)

TEXT_FIELDS = (
    "text",
    "full_text",
    "document_text",
    "body_text",
)

REVIEW_ANCHORS = (
    "systematic review",
    "meta-analysis",
    "meta analysis",
    "review",
    "included",
    "identified",
    "searched",
    "search",
    "results",
    "methods",
    "participants",
    "patients",
    "studies",
    "trials",
    "vaccine",
    "vaccination",
    "safety",
    "effectiveness",
    "efficacy",
    "coverage",
    "uptake",
    "hesitancy",
    "immunogenicity",
)

EXTRACTION_ANCHORS = (
    "number of studies",
    "participants",
    "patients",
    "n =",
    "literature search",
    "last search",
    "databases",
    "medline",
    "pubmed",
    "embase",
    "through",
    "until",
    "up to",
)


def _clean_text(value: str | None) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text


def _norm(text: str) -> str:
    """Normalise text for fuzzy boundary matching: lowercase, collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_body_text(pdf_text: str | None, abstract: str | None = None) -> str:
    """
    Return the body text of a paper extracted from raw PDF text.

    The body is everything *after* the abstract (Introduction, Methods,
    Results, Discussion, Conclusions, etc.).  Three strategies are tried
    in order:

    1. **Abstract boundary** — if ``abstract`` is supplied and its last
       ~60 normalised characters can be found in the normalised PDF text,
       body starts immediately after that match.
    2. **Section header** — scan the PDF text line-by-line for canonical
       body-section headers (Introduction, Methods, Background, …).
    3. **Fallback** — return the full PDF text unchanged (better than
       returning nothing).

    Parameters
    ----------
    pdf_text : str | None
        Raw text extracted from the PDF (output of a pdfminer / pdfplumber
        extraction).
    abstract : str | None
        Known abstract text from the database record, used as a boundary
        anchor.  Can be ``None`` / empty.

    Returns
    -------
    str
        Cleaned body text, or ``""`` if ``pdf_text`` is empty/None.
    """
    if not pdf_text:
        return ""

    pdf_text_clean = re.sub(r"\s+", " ", pdf_text).strip()

    # ── Strategy 1: abstract tail matching ────────────────────────────────────
    if abstract:
        norm_abstract = _norm(abstract)
        norm_pdf = _norm(pdf_text_clean)
        # Use the last 60 chars of the abstract as an anchor (robust to
        # truncated or slightly differently formatted abstracts)
        tail = norm_abstract[-60:].strip()
        if len(tail) >= 30:
            idx = norm_pdf.rfind(tail)
            if idx != -1:
                # Map normalised index back to original text position
                # (character counts diverge slightly; use a ratio estimate)
                ratio = len(pdf_text_clean) / max(len(norm_pdf), 1)
                approx_end = int((idx + len(tail)) * ratio)
                body_candidate = pdf_text_clean[approx_end:].strip()
                if len(body_candidate) > 200:
                    return body_candidate

    # ── Strategy 2: section header scan ───────────────────────────────────────
    lines = pdf_text_clean.split(". ")
    # Re-split on actual newlines if the original had them
    if "\n" in pdf_text:
        lines = pdf_text.splitlines()

    for i, line in enumerate(lines):
        line_stripped = line.strip()
        if not line_stripped:
            continue
        for pattern in BODY_SECTION_HEADERS:
            if re.match(pattern, line_stripped, flags=re.IGNORECASE):
                body = "\n".join(lines[i:]).strip()
                if len(body) > 200:
                    return re.sub(r"\s+", " ", body).strip()
                break

    # ── Strategy 3: fallback — return full text ────────────────────────────────
    return pdf_text_clean


def _get_resolved_text(text_row: dict[str, Any]) -> str:
    for field in TEXT_FIELDS:
        cleaned = _clean_text(text_row.get(field))
        if cleaned:
            return cleaned
    return ""


def resolve_input_text_mode(text_row: dict[str, Any], requested_mode: str = "auto") -> str:
    mode = (requested_mode or "auto").strip()
    if mode not in TEXT_MODE_CHOICES:
        raise ValueError(f"Unsupported text mode: {mode}")
    if mode != "auto":
        return mode
    return "hybrid_review_focused" if _get_resolved_text(text_row) else "title_abstract"


def has_full_text(text_row: dict[str, Any]) -> bool:
    """Return True when the row has a resolved PDF / full-text field."""
    return bool(_get_resolved_text(text_row))


def infer_text_source(text_row: dict[str, Any]) -> str:
    explicit_source = _clean_text(text_row.get("text_source"))
    if explicit_source:
        return explicit_source
    return "resolved_text" if _get_resolved_text(text_row) else "title_abstract"


def _split_segments(text: str) -> list[str]:
    if not text:
        return []
    paragraphs = re.split(r"(?:\r?\n){2,}", text)
    segments: list[str] = []
    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph) <= 420:
            segments.append(paragraph)
            continue
        for sentence in re.split(r"(?<=[\.\?!])\s+", paragraph):
            cleaned = re.sub(r"\s+", " ", sentence).strip()
            if cleaned:
                segments.append(cleaned)
    return segments


def _normalized_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _score_segment(segment: str, abstract: str) -> float:
    lowered = segment.lower()
    score = 0.0

    review_hits = sum(1 for anchor in REVIEW_ANCHORS if anchor in lowered)
    extraction_hits = sum(1 for anchor in EXTRACTION_ANCHORS if anchor in lowered)
    score += review_hits * 1.0
    score += extraction_hits * 1.4

    if re.search(r"\b\d{4}\b", segment):
        score += 0.4
    if re.search(r"\b(?:n\s*=\s*|[0-9]{2,}(?:,[0-9]{3})*)\b", segment, flags=re.IGNORECASE):
        score += 0.6
    if re.search(r"\b(?:included|identified|pooled|analysed|analyzed|searched|updated)\b", lowered):
        score += 0.6
    if re.search(r"\b(?:results|methods|conclusion|background|findings)\b", lowered):
        score += 0.25

    length = len(segment)
    if 80 <= length <= 360:
        score += 0.4
    elif length < 40:
        score -= 0.75
    elif length > 650:
        score -= 0.5

    if abstract and _normalized_key(segment) == _normalized_key(abstract):
        score -= 2.0

    return score


def _select_salient_segments(
    resolved_text: str,
    *,
    abstract: str,
    max_segments: int,
) -> list[str]:
    ranked: list[tuple[float, str]] = []
    seen: set[str] = set()
    for segment in _split_segments(resolved_text):
        key = _normalized_key(segment)
        if not key or key in seen:
            continue
        seen.add(key)
        score = _score_segment(segment, abstract)
        if score <= 0:
            continue
        ranked.append((score, segment))

    ranked.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    return [segment for _score, segment in ranked[: max(0, max_segments)]]


def _truncate_with_budget(parts: list[str], max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    built: list[str] = []
    used = 0
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        delimiter = "\n\n" if built else ""
        addition = delimiter + cleaned
        if used + len(addition) <= max_chars:
            built.append(cleaned)
            used += len(addition)
            continue
        remaining = max_chars - used - len(delimiter)
        if remaining > 120:
            built.append(cleaned[: remaining - 1].rstrip() + "…")
        break
    return "\n\n".join(built).strip()


def build_input_text(
    text_row: dict[str, Any],
    *,
    text_mode: str = "auto",
    max_chars: int = 2500,
    max_evidence_snippets: int = 8,
) -> str:
    """
    Build the input string for a paper row given the requested text mode.

    Modes
    -----
    abstract_only
        Title + database abstract only.  Used as the baseline condition for
        the abstract-vs-full-text comparison study.  No PDF content is used
        even when a PDF is available.
    body_only
        Title + the body portion of the PDF text (everything after the
        abstract section).  Isolates the *incremental* signal from the full
        text beyond what is already in the abstract.
    title_abstract
        Legacy alias for ``abstract_only``.  Title + abstract, no PDF.
    resolved_text
        Title + abstract + raw full-text (potentially very long; use
        ``max_chars`` to cap).
    hybrid_review_focused
        Title + abstract + top-scored evidence snippets extracted from the
        body text.  Best for annotation inference (default when PDF exists).
    auto
        Picks ``hybrid_review_focused`` when a PDF text field is present,
        otherwise falls back to ``title_abstract``.
    """
    resolved_mode = resolve_input_text_mode(text_row, text_mode)
    title = _clean_text(text_row.get("title"))
    abstract = _clean_text(text_row.get("abstract"))
    resolved_text = _get_resolved_text(text_row)

    # ── abstract_only / title_abstract ────────────────────────────────────────
    if resolved_mode in ("abstract_only", "title_abstract"):
        parts = []
        if title:
            parts.append(f"Title: {title}")
        if abstract:
            parts.append(f"Abstract: {abstract}")
        return _truncate_with_budget(parts, max_chars)

    # ── body_only ─────────────────────────────────────────────────────────────
    if resolved_mode == "body_only":
        parts = []
        if title:
            parts.append(f"Title: {title}")
        if resolved_text:
            body = extract_body_text(resolved_text, abstract)
            if body:
                parts.append(f"Body Text: {body}")
            else:
                # No body separated — fall back to abstract so we're not empty
                if abstract:
                    parts.append(f"Abstract: {abstract}")
        elif abstract:
            # No PDF at all — fall back gracefully
            parts.append(f"Abstract: {abstract}")
        return _truncate_with_budget(parts, max_chars)

    # ── resolved_text ─────────────────────────────────────────────────────────
    if resolved_mode == "resolved_text":
        parts = []
        if title:
            parts.append(f"Title: {title}")
        if abstract:
            parts.append(f"Abstract: {abstract}")
        if resolved_text:
            parts.append(f"Full Text: {resolved_text}")
        return _truncate_with_budget(parts, max_chars)

    # ── hybrid_review_focused (default when PDF available) ────────────────────
    parts = []
    if title:
        parts.append(f"Title: {title}")
    if abstract:
        parts.append(f"Abstract: {abstract}")

    if resolved_text:
        snippets = _select_salient_segments(
            resolved_text,
            abstract=abstract,
            max_segments=max_evidence_snippets,
        )
        if snippets:
            evidence_block = "Key Evidence Snippets:\n" + "\n".join(f"- {snippet}" for snippet in snippets)
            parts.append(evidence_block)
        elif not abstract:
            parts.append(f"Full Text: {resolved_text}")

    return _truncate_with_budget(parts, max_chars)
