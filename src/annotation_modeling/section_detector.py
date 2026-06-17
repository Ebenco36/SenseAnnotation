"""
section_detector.py
====================
Detect and extract named sections from raw PDF text.

Academic papers follow a standard structure:
  Abstract → Introduction → Methods → Results → Discussion → Conclusions → References

This module splits the raw PDF dump into those sections so downstream
code can send only the relevant parts (Methods + Results) to the annotator,
rather than the full 50k–600k character dump.

Public API
----------
detect_sections(pdf_text, abstract=None) → SectionMap
    Returns a dict with keys: abstract, introduction, methods, results,
    discussion, conclusions, references, other.
    Values are the extracted text for each section (empty string if not found).

get_annotation_context(pdf_text, abstract=None, max_chars=6000) → str
    Returns a single string combining the most annotation-relevant sections
    (Methods + Results), truncated to max_chars.  Falls back to the whole
    body if sections cannot be detected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# ── Section header patterns ────────────────────────────────────────────────────
# Ordered from most specific to least specific within each section group.
# Each entry is (canonical_name, compiled_regex).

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
    ("methods",       r"^(?:\d+[\.\s]+)?search\s+strategy\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?literature\s+search\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?data\s+(?:collection|extraction|sources)\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?eligibility\s+criteria\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?selection\s+criteria\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?inclusion\s+(?:and\s+exclusion\s+)?criteria\b"),
    ("methods",       r"^(?:\d+[\.\s]+)?systematic\s+review\s+methods?\b"),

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

# Canonical section order (used for ordering and fallback merging)
SECTION_ORDER = ["abstract", "introduction", "methods", "results", "discussion", "conclusions", "references"]


@dataclass
class SectionMap:
    abstract:     str = ""
    introduction: str = ""
    methods:      str = ""
    results:      str = ""
    discussion:   str = ""
    conclusions:  str = ""
    references:   str = ""
    other:        str = ""   # text before the first recognised section

    def has_section(self, name: str) -> bool:
        return bool(getattr(self, name, "").strip())

    def body_text(self) -> str:
        """Full text minus abstract and references."""
        parts = [self.introduction, self.methods, self.results,
                 self.discussion, self.conclusions]
        return "\n\n".join(p for p in parts if p.strip())

    def annotation_context(self) -> str:
        """Methods + Results — the most annotation-relevant sections."""
        parts = [s for s in (self.methods, self.results) if s.strip()]
        return "\n\n".join(parts)

    def to_dict(self) -> dict[str, str]:
        return {k: getattr(self, k) for k in
                ["abstract", "introduction", "methods", "results",
                 "discussion", "conclusions", "references", "other"]}


# ── Core detection ─────────────────────────────────────────────────────────────

def _is_header_line(line: str) -> tuple[bool, str]:
    """
    Return (True, canonical_name) if the line looks like a section header,
    else (False, "").

    A header line must:
    - be short (≤ 80 chars after stripping)
    - match one of the section patterns
    - not end with a sentence-terminating punctuation (avoids false positives
      inside paragraph text)
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False, ""
    # Skip lines that look like running text sentences
    if stripped.endswith((".", "?", "!", ",")):
        return False, ""
    for name, pattern in SECTION_PATTERNS:
        if pattern.match(stripped):
            return True, name
    return False, ""


def detect_sections(
    pdf_text: str | None,
    abstract: str | None = None,
) -> SectionMap:
    """
    Parse *pdf_text* and return a :class:`SectionMap` with each detected
    section's text.

    Parameters
    ----------
    pdf_text:
        Raw text extracted from a PDF (newlines preserved).
    abstract:
        Known clean abstract from the database record.  When supplied, it is
        used to pre-populate the ``abstract`` field of the map if the PDF
        header scan does not find an explicit Abstract section.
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
    sm.other = "\n".join(section_texts["other"]).strip()

    # If no abstract section found in PDF but we have the DB abstract, keep it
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
    1. Methods + Results sections (best — contains num_studies, participants, dates)
    2. Full body text minus abstract/references (fallback if sections not detected)
    3. Full PDF text (last resort)

    Parameters
    ----------
    pdf_text : str | None
        Raw PDF text.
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

    if sm.has_section("methods") or sm.has_section("results"):
        ctx = sm.annotation_context()
        return ctx[:max_chars], "methods_results"

    body = sm.body_text()
    if body:
        return body[:max_chars], "body_text"

    return pdf_text.strip()[:max_chars], "full_text"
