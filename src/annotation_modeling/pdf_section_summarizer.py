"""
pdf_section_summarizer.py
==========================
Two-stage annotation pipeline for papers with full PDF text.

Stage 1 — Structured Extraction (this module)
    Claude Haiku reads the Methods + Results sections in full and extracts
    a compact structured summary (~600 chars) that captures every
    annotation-relevant fact:
        - number of included studies
        - total participants
        - date of last literature search
        - study designs used
        - population groups studied
        - key outcomes measured
        - any vaccine names mentioned

Stage 2 — Label Generation (generate_silver_labels_llm.py)
    The annotator Claude receives:
        Title + Abstract + Structured Summary + Key Evidence Snippets
    This gives it:
        - full abstract signal (disease, topic, review_type)
        - structured facts from body (num_studies, participants, date)
        - snippet safety net (catches anything the summary missed)

Why two stages?
    The Methods + Results of a systematic review can be 15,000–50,000 chars.
    Sending that raw to the annotator is expensive and confusing.
    The summarizer collapses it to ~600 chars of structured facts — nothing
    important is lost, and the annotator gets a clean, focused input.

Caching
    Summaries are cached in a JSONL sidecar file so the summarizer only
    runs once per paper.  Subsequent runs skip already-summarised papers.

Public API
----------
PDFSectionSummarizer(client, model, cache_path)
    .summarize(primary_id, pdf_text, abstract) → str
        Returns a structured summary string, loading from cache if available.

build_full_annotation_input(abstract, structured_summary, snippets, title,
                             max_chars) → str
    Assembles the final input string for the annotator.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from .section_detector import detect_sections, get_annotation_context
from .text_representation import _select_salient_segments, _truncate_with_budget


# ── Summarisation prompt ──────────────────────────────────────────────────────

_SUMMARIZE_SYSTEM = """You are a precise biomedical data extractor.
Read the Methods and Results sections of a systematic review or meta-analysis
and extract ONLY the following facts as a compact JSON object.
Return null for any fact not clearly stated. Be exact — copy numbers verbatim.

OUTPUT FORMAT (single JSON object, no markdown):
{
  "num_studies": "<integer or null>",
  "num_participants": "<integer string without commas, or null>",
  "date_of_last_search": "<date string as written, or null>",
  "study_designs": ["<design>", ...],
  "population_groups": ["<group>", ...],
  "outcomes_measured": ["<outcome>", ...],
  "databases_searched": ["<database>", ...],
  "vaccines_mentioned": ["<vaccine>", ...]
}

Rules:
- num_studies: total number of included PRIMARY studies (not reviews)
- num_participants: total across all included studies (not per study)
- date_of_last_search: when was the literature search last run (e.g. "March 2021")
- study_designs: types of studies included (RCT, cohort, case_control, etc.)
- population_groups: age groups or clinical groups studied
- outcomes_measured: what clinical outcomes were measured
- databases_searched: PubMed, Embase, Cochrane, etc.
- vaccines_mentioned: specific vaccine names or types
"""


def _build_summarize_prompt(methods_text: str, results_text: str, max_chars: int) -> str:
    """Build the user message for the summarizer."""
    parts = []
    if methods_text.strip():
        parts.append(f"METHODS:\n{methods_text.strip()}")
    if results_text.strip():
        parts.append(f"RESULTS:\n{results_text.strip()}")
    combined = "\n\n".join(parts)
    # Hard cap to avoid token overflow
    return combined[:max_chars]


def _format_summary(raw: dict) -> str:
    """
    Convert the raw JSON summary dict into a compact readable string
    that fits naturally into the annotator's input context.

    Example output:
        Studies: 42 | Participants: 156,204 | Last search: March 2021
        Study designs: cohort, RCT
        Populations: adults, elderly
        Outcomes: infection, hospitalization
        Databases: PubMed, Embase, Cochrane
        Vaccines: influenza vaccine, Fluzone
    """
    lines = []

    facts = []
    if raw.get("num_studies"):
        facts.append(f"Studies: {raw['num_studies']}")
    if raw.get("num_participants"):
        n = str(raw["num_participants"]).replace(",", "")
        if n.isdigit():
            facts.append(f"Participants: {int(n):,}")
        else:
            facts.append(f"Participants: {raw['num_participants']}")
    if raw.get("date_of_last_search"):
        facts.append(f"Last search: {raw['date_of_last_search']}")
    if facts:
        lines.append(" | ".join(facts))

    def _list_line(label: str, items) -> str | None:
        if not items or not isinstance(items, list):
            return None
        cleaned = [str(i).strip() for i in items if str(i).strip()]
        if not cleaned:
            return None
        return f"{label}: {', '.join(cleaned[:6])}"

    for label, key in [
        ("Study designs",  "study_designs"),
        ("Populations",    "population_groups"),
        ("Outcomes",       "outcomes_measured"),
        ("Databases",      "databases_searched"),
        ("Vaccines",       "vaccines_mentioned"),
    ]:
        line = _list_line(label, raw.get(key))
        if line:
            lines.append(line)

    return "\n".join(lines) if lines else ""


# ── Summariser class ──────────────────────────────────────────────────────────

class PDFSectionSummarizer:
    """
    Summarise the Methods + Results sections of a paper into a compact
    structured string, with caching.

    Parameters
    ----------
    client : anthropic.Anthropic
        Initialised Anthropic client.
    model : str
        Claude model to use for summarisation (default: claude-haiku-4-5).
    cache_path : str | Path | None
        JSONL file to persist summaries.  Each line is
        ``{"primary_id": ..., "summary": ...}``.
        Pass ``None`` to disable caching.
    max_section_chars : int
        Max characters of Methods + Results sent to the summariser.
        Default 12,000 (covers most papers; ~3,000 tokens).
    """

    def __init__(
        self,
        client,
        model: str = "claude-haiku-4-5",
        cache_path: str | Path | None = None,
        max_section_chars: int = 12_000,
    ) -> None:
        self._client = client
        self._model = model
        self._max_section_chars = max_section_chars
        self._cache: dict[str, str] = {}
        self._cache_path = Path(cache_path) if cache_path else None
        if self._cache_path and self._cache_path.exists():
            self._load_cache()

    # ── cache helpers ─────────────────────────────────────────────────────────

    def _load_cache(self) -> None:
        with self._cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    pid = str(rec.get("primary_id") or "").strip()
                    summary = rec.get("summary", "")
                    if pid:
                        self._cache[pid] = summary
                except json.JSONDecodeError:
                    continue

    def _save_to_cache(self, primary_id: str, summary: str) -> None:
        self._cache[primary_id] = summary
        if self._cache_path:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"primary_id": primary_id, "summary": summary}) + "\n")

    # ── summarisation ─────────────────────────────────────────────────────────

    def summarize(
        self,
        primary_id: str | int,
        pdf_text: str,
        abstract: str | None = None,
        max_retries: int = 3,
    ) -> str:
        """
        Return a compact structured summary of the Methods + Results sections.

        Returns an empty string if:
        - no Methods or Results section can be detected
        - the API call fails after max_retries

        The summary is cached by primary_id.
        """
        pid = str(primary_id).strip()

        # Check cache first
        if pid in self._cache:
            return self._cache[pid]

        # Detect sections
        sm = detect_sections(pdf_text, abstract)

        methods = sm.methods.strip()
        results = sm.results.strip()

        if not methods and not results:
            # No sections detected — nothing to summarise
            self._save_to_cache(pid, "")
            return ""

        prompt = _build_summarize_prompt(methods, results, self._max_section_chars)
        if not prompt.strip():
            self._save_to_cache(pid, "")
            return ""

        # Call Claude
        for attempt in range(max_retries):
            try:
                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=300,
                    system=_SUMMARIZE_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw_text = response.content[0].text.strip()
                # Strip markdown fences
                if raw_text.startswith("```"):
                    raw_text = raw_text.split("```")[1]
                    if raw_text.startswith("json"):
                        raw_text = raw_text[4:]
                    raw_text = raw_text.strip()

                raw = json.loads(raw_text)
                summary = _format_summary(raw)
                self._save_to_cache(pid, summary)
                return summary

            except json.JSONDecodeError:
                if attempt < max_retries - 1:
                    time.sleep(1.0)
                    continue
                self._save_to_cache(pid, "")
                return ""

            except Exception as exc:
                if "rate" in str(exc).lower():
                    wait = 30 * (attempt + 1)
                    time.sleep(wait)
                elif attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                else:
                    self._save_to_cache(pid, "")
                    return ""

        self._save_to_cache(pid, "")
        return ""

    @property
    def cache_size(self) -> int:
        return len(self._cache)


# ── Final input assembly ──────────────────────────────────────────────────────

def build_full_annotation_input(
    title: str,
    abstract: str,
    structured_summary: str,
    pdf_text: str | None = None,
    max_chars: int = 3500,
    max_snippets: int = 6,
) -> tuple[str, str]:
    """
    Assemble the final annotation input string combining:
      1. Title
      2. Abstract
      3. Structured summary from Methods + Results (if available)
      4. Key evidence snippets (safety net for anything the summary missed)

    Parameters
    ----------
    title, abstract : str
        From the database record.
    structured_summary : str
        Output of :meth:`PDFSectionSummarizer.summarize`.
    pdf_text : str | None
        Raw PDF text — used only to generate snippet safety net.
    max_chars : int
        Hard cap on total output length.
    max_snippets : int
        Number of evidence snippets to append as safety net.

    Returns
    -------
    (input_text, text_mode)
        *text_mode* is one of:
        - "abstract_summary_snippets"  (full pipeline, all three layers)
        - "abstract_summary"           (summary present, no snippets)
        - "abstract_snippets"          (snippets only, no summary)
        - "abstract_only"              (no PDF content at all)
    """
    parts: list[str] = []
    mode_parts: list[str] = []

    if title.strip():
        parts.append(f"Title: {title.strip()}")
    if abstract.strip():
        parts.append(f"Abstract: {abstract.strip()}")
        mode_parts.append("abstract")

    if structured_summary.strip():
        parts.append(f"Structured Summary (from Methods & Results):\n{structured_summary.strip()}")
        mode_parts.append("summary")

    # Safety-net snippets — only add if we have room and a PDF
    if pdf_text:
        from .section_detector import detect_sections as _ds
        sm = _ds(pdf_text, abstract)
        # Use body text (skip abstract which is already included)
        body = sm.body_text() or pdf_text
        snippets = _select_salient_segments(
            body,
            abstract=abstract,
            max_segments=max_snippets,
        )
        if snippets:
            # Only include snippets that add new info not in the summary
            summary_lower = structured_summary.lower()
            novel = []
            for s in snippets:
                # Skip if the core numbers from this snippet are already in summary
                key_phrase = s[:40].lower().strip()
                if key_phrase not in summary_lower:
                    novel.append(s)
            if novel:
                parts.append(
                    "Key Evidence Snippets:\n"
                    + "\n".join(f"- {s}" for s in novel[:max_snippets])
                )
                mode_parts.append("snippets")

    text_mode = "_".join(mode_parts) if mode_parts else "abstract_only"
    input_text = _truncate_with_budget(parts, max_chars)
    return input_text, text_mode
