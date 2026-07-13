"""
section_detector.py
====================
Detect and extract named sections from raw document text.

Academic papers follow a standard structure:
  Title → Abstract → Introduction → Methods → Search Strategy → Results → Discussion → Conclusions → References

This module splits the raw document dump into those sections so downstream
code can send only the relevant parts (Methods + Search Strategy + Results)
to the annotator, rather than the full 50k–600k character dump.

Input can be either plain text (e.g. PyMuPDF's raw PDF extraction) or
Markdown (e.g. MarkItDown's conversion output, which renders headings as
ATX '#'/'##' markup rather than bare lines) — header matching strips
Markdown heading syntax before testing against the known section
vocabulary, so both input shapes are recognised identically.

Public API
----------
detect_sections(pdf_text, abstract=None) → SectionMap
    Returns a dict with keys: title, abstract, introduction, methods,
    search_strategy, results, discussion, conclusions, references, other.
    Values are the extracted text for each section (empty string if not found).

get_annotation_context(pdf_text, abstract=None, max_chars=6000) → str
    Returns a single string combining the most annotation-relevant sections
    (Methods + Search Strategy + Results), truncated to max_chars.  Falls
    back to the whole body if sections cannot be detected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# ── Section header patterns ────────────────────────────────────────────────────
# Ordered from most specific to least specific within each section group.
# Each entry is (canonical_name, compiled_regex). Patterns are matched against
# the line *after* Markdown heading syntax has been stripped (see
# _strip_heading_markup), so they never need to account for '#'/'**' markup
# themselves.

_RAW_PATTERNS: list[tuple[str, str]] = [
    # ── abstract ──────────────────────────────────────────────────────────────
    ("abstract",      r"^abstract\b"),
    ("abstract",      r"^s\s*u\s*m\s*m\s*a\s*r\s*y\b"),         # spaced letters from OCR

    # ── introduction / background ─────────────────────────────────────────────
    ("introduction",  r"^(?:\d+[\.\s]+)?introduction\b"),
    ("introduction",  r"^(?:\d+[\.\s]+)?background\b"),
    ("introduction",  r"^(?:\d+[\.\s]+)?overview\b"),

    # ── methods ───────────────────────────────────────────────────────────────
    ("methods",       r"^(?:\d+[\.\s]+)?methods?\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?materials?\s+and\s+methods?\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?patients?\s+and\s+methods?\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?study\s+design\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?data\s+(?:collection|extraction)\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?eligibility\s+criteria\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?selection\s+criteria\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?inclusion\s+(?:and\s+exclusion\s+)?criteria\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?systematic\s+review\s+methods?\b"),

    # ── search strategy ──────────────────────────────────────────────────────
    # Split out from "methods" — AMSTAR2 Item 4 (comprehensive literature
    # search) and the date_of_last_lit extraction field both care about this
    # specifically, and folding it into the generic methods bucket made it
    # invisible to reviewers checking what text the model actually used.
    ("search_strategy", r"^(?:\d+[\.\s]+)?search\s+strategy\b"),
    ("search_strategy", r"^(?:\d+[\.\s]+)?literature\s+search\b"),
    ("search_strategy", r"^(?:\d+[\.\s]+)?search\s+methods?\b"),
    ("search_strategy", r"^(?:\d+[\.\s]+)?data\s+sources?(?:\s+and\s+searches?)?\b"),
    ("search_strategy", r"^(?:\d+[\.\s]+)?information\s+sources?\b"),

    # ── results ───────────────────────────────────────────────────────────────
    ("results",       r"^(?:\d+[\.\s]+)?results?\b"),
    ("results",       r"^(?:\d+[\.\s]+)?findings?\b"),
    ("results",       r"^(?:\d+[\.\s]+)?outcomes?\b"),
    ("results",       r"^(?:\d+[\.\s]+)?evidence\b"),

    # ── discussion ────────────────────────────────────────────────────────────
    ("discussion",    r"^(?:\d+[\.\s]+)?discussion\b"),
    ("discussion",    r"^(?:\d+[\.\s]+)?interpretation\b"),

    # ── conclusions ───────────────────────────────────────────────────────────
    ("conclusions",   r"^(?:\d+[\.\s]+)?conclusions?\b"),
    ("conclusions",   r"^(?:\d+[\.\s]+)?conclusion\s+and\s+(?:recommendation|implication)s?\b"),
    ("conclusions",   r"^(?:\d+[\.\s]+)?summary\s+and\s+conclusions?\b"),
    ("conclusions",   r"^(?:\d+[\.\s]+)?implications?\b"),

    # ── references ────────────────────────────────────────────────────────────
    ("references",    r"^(?:\d+[\.\s]+)?references?\b"),
    ("references",    r"^(?:\d+[\.\s]+)?bibliography\b"),
    ("references",    r"^(?:\d+[\.\s]+)?cited\s+literature\b"),
]

SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in _RAW_PATTERNS
]

# Canonical section order (used for ordering and fallback merging).
# "title" is deliberately not included — it is not detected via header
# pattern matching like the others, but pulled out of the "other" preamble
# bucket by _extract_title() as a separate post-processing step.
SECTION_ORDER = [
    "abstract", "introduction", "methods", "search_strategy", "results",
    "discussion", "conclusions", "references",
]

# Sections combined into get_annotation_context() / SectionMap.annotation_context() —
# exposed so callers can report which sections actually fed the model without
# duplicating this list.
ANNOTATION_CONTEXT_SECTIONS = ("methods", "search_strategy", "results")


# ── Markdown heading normalization ─────────────────────────────────────────────
# MarkItDown (the primary document-to-text converter) renders headings as
# ATX Markdown ('# Heading', '## Heading', ...); some less-structured source
# documents come through as a bold-wrapped line instead. Header pattern
# matching strips this markup first so the same _RAW_PATTERNS vocabulary
# recognises headings regardless of which shape they arrive in.

_ATX_HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_BOLD_WRAP_RE = re.compile(r"^(?:\*\*|__)(.+?)(?:\*\*|__)$")


def _strip_heading_markup(line: str) -> tuple[str, int]:
    """
    Strip Markdown heading syntax from *line*.

    Returns (text_without_markup, heading_level):
      - heading_level 1-6 for an ATX heading ('#'..'######'), value = '#' count
      - heading_level 0 for a bold-wrapped line ('**Text**' / '__Text__')
      - heading_level -1 if no heading markup was present (plain text)
    """
    stripped = line.strip()
    atx_match = _ATX_HEADING_RE.match(stripped)
    if atx_match:
        hashes = len(stripped) - len(stripped.lstrip("#"))
        return atx_match.group(1).strip(), hashes
    bold_match = _BOLD_WRAP_RE.match(stripped)
    if bold_match:
        return bold_match.group(1).strip(), 0
    return stripped, -1


@dataclass
class SectionMap:
    title:            str = ""   # document title, pulled from the preamble — see _extract_title
    abstract:         str = ""
    introduction:     str = ""
    methods:          str = ""
    search_strategy:  str = ""
    results:          str = ""
    discussion:       str = ""
    conclusions:      str = ""
    references:       str = ""
    other:            str = ""   # text before the first recognised section, minus any extracted title

    def has_section(self, name: str) -> bool:
        return bool(getattr(self, name, "").strip())

    def body_text(self) -> str:
        """Full text minus title, abstract, and references."""
        parts = [self.introduction, self.methods, self.search_strategy,
                 self.results, self.discussion, self.conclusions]
        return "\n\n".join(p for p in parts if p.strip())

    def annotation_context(self) -> str:
        """Methods + Search Strategy + Results — the most annotation-relevant sections."""
        parts = [getattr(self, name) for name in ANNOTATION_CONTEXT_SECTIONS]
        return "\n\n".join(p for p in parts if p.strip())

    def to_dict(self) -> dict[str, str]:
        return {k: getattr(self, k) for k in
                ["title", "abstract", "introduction", "methods", "search_strategy", "results",
                 "discussion", "conclusions", "references", "other"]}


# ── Core detection ─────────────────────────────────────────────────────────────

def _is_header_line(line: str) -> tuple[bool, str]:
    """
    Return (True, canonical_name) if the line looks like a section header,
    else (False, "").

    A header line must, after stripping any Markdown heading markup:
    - be short (≤ 80 chars after stripping)
    - match one of the section patterns
    - not end with a sentence-terminating punctuation (avoids false positives
      inside paragraph text)
    """
    text, _heading_level = _strip_heading_markup(line)
    if not text or len(text) > 80:
        return False, ""
    # Skip lines that look like running text sentences
    if text.endswith((".", "?", "!", ",")):
        return False, ""
    for name, pattern in SECTION_PATTERNS:
        if pattern.match(text):
            return True, name
    return False, ""


def _extract_title(other_text: str) -> tuple[str, str]:
    """
    Pull an explicit Markdown H1 heading ('# Title') out of the "other"
    bucket (the text before the first recognised section) and report it as
    the document title, rather than leaving it mixed in with running-header
    or page-number noise.

    Only the first non-blank line of the preamble is eligible, and only an
    explicit H1 counts — deliberately does not guess a title from a bare
    short line, since running headers and journal names are often short,
    unpunctuated single lines too, and a wrong title is worse than no title.
    """
    if not other_text.strip():
        return "", other_text

    lines = other_text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        text, heading_level = _strip_heading_markup(stripped)
        if heading_level == 1 and text:
            remaining = lines[:index] + lines[index + 1:]
            return text, "\n".join(remaining).strip()
        break  # only the first non-blank line is eligible

    return "", other_text


def detect_sections(
    pdf_text: str | None,
    abstract: str | None = None,
) -> SectionMap:
    """
    Parse *pdf_text* and return a :class:`SectionMap` with each detected
    section's text. Accepts either plain text or Markdown input.

    Parameters
    ----------
    pdf_text:
        Raw text extracted from a document (newlines preserved). May be
        plain text or Markdown (e.g. MarkItDown output).
    abstract:
        Known clean abstract from the database record.  When supplied, it is
        used to pre-populate the ``abstract`` field of the map if the
        document header scan does not find an explicit Abstract section.
    """
    sm = SectionMap()

    if abstract:
        sm.abstract = abstract.strip()

    if not pdf_text or not pdf_text.strip():
        return sm

    lines = pdf_text.splitlines()

    current_section: str = "other"
    current_lines: list[str] = []
    section_texts: dict[str, list[str]] = {s: [] for s in SECTION_ORDER + ["other"]}

    for line in lines:
        is_hdr, name = _is_header_line(line)
        if is_hdr:
            # Flush current buffer
            section_texts[current_section].extend(current_lines)
            current_lines = []
            current_section = name
        else:
            current_lines.append(line)

    # Flush final buffer
    section_texts[current_section].extend(current_lines)

    # Populate SectionMap
    for sec in SECTION_ORDER:
        text = "\n".join(section_texts[sec]).strip()
        if text:
            setattr(sm, sec, text)

    other_text = "\n".join(section_texts["other"]).strip()
    sm.title, sm.other = _extract_title(other_text)

    # If no abstract section found in the document but we have the DB
    # abstract, keep it
    if not sm.abstract and abstract:
        sm.abstract = abstract.strip()

    return sm


def get_annotation_context(
    pdf_text: str | None,
    abstract: str | None = None,
    max_chars: int = 6000,
) -> tuple[str, str]:
    """
    Return ``(context_text, source_description)`` for use in annotation.

    Tries, in order:
    1. Methods + Search Strategy + Results sections (best — contains num_studies,
       participants, dates)
    2. Full body text minus title/abstract/references (fallback if sections
       not detected)
    3. Full document text (last resort)

    Parameters
    ----------
    pdf_text : str | None
        Raw document text (plain text or Markdown).
    abstract : str | None
        Known abstract from DB (used as fallback for the abstract field).
    max_chars : int
        Hard cap on returned text length.

    Returns
    -------
    (text, source)
        *source* is one of "methods_results", "body_text", "full_text".
    """
    if not pdf_text:
        return "", "none"

    sm = detect_sections(pdf_text, abstract)

    if any(sm.has_section(name) for name in ANNOTATION_CONTEXT_SECTIONS):
        ctx = sm.annotation_context()
        return ctx[:max_chars], "methods_results"

    body = sm.body_text()
    if body:
        return body[:max_chars], "body_text"

    return pdf_text.strip()[:max_chars], "full_text"
