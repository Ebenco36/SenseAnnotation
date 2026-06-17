#!/usr/bin/env python3
"""
generate_silver_labels_llm.py

Generate LLM-based silver labels for all_db papers using the Claude API.
Output is a JSONL file in the same schema as annotation_gold.jsonl, ready
for use as training data when fine-tuning PubMedBERT from scratch.

Pipeline:
  1. Reads annotation candidates (primary_id, doi, title, abstract) from a
     JSONL exported by RunAnnotationInference.py --export-only.
  2. Optionally enriches candidates with full PDF text from a document-backed
     training texts CSV (--texts).  Papers with PDFs use hybrid_review_focused
     mode (title + abstract + key evidence snippets from body); papers without
     PDFs fall back to abstract_only mode.
  3. Calls Claude with a structured-output prompt (few-shot, JSON schema).
  4. Writes each result immediately to the output JSONL (checkpoint-safe).
  5. Supports resuming from a partial run.

Usage:
    python generate_silver_labels_llm.py \\
        --candidates outputs/annotation_runs/all_db_candidates_full.jsonl \\
        --texts      outputs/annotation_runs/document_backed_training_texts_400.csv \\
        --output     outputs/annotation_runs/annotation_silver_llm.jsonl \\
        --gold-examples outputs/annotation_runs/annotation_gold_my50.jsonl \\
        --model claude-haiku-4-5

    # Without PDFs (abstract-only fallback for all papers):
    python generate_silver_labels_llm.py \\
        --candidates outputs/annotation_runs/all_db_candidates_full.jsonl \\
        --output     outputs/annotation_runs/annotation_silver_llm.jsonl \\
        --gold-examples outputs/annotation_runs/annotation_gold_my50.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import anthropic as _anthropic
except ImportError:
    _anthropic = None  # type: ignore[assignment]

from annotation_modeling.io_utils import load_jsonl, write_jsonl  # noqa: E402
from annotation_modeling.ontology import normalize_task_label  # noqa: E402
from annotation_modeling.text_representation import build_input_text, has_full_text  # noqa: E402
from annotation_modeling.pdf_section_summarizer import PDFSectionSummarizer, build_full_annotation_input  # noqa: E402


# ── Full-text index ───────────────────────────────────────────────────────────

def _load_texts_index(texts_csv: str | Path) -> tuple[dict, dict]:
    """
    Load a document-backed training texts CSV and return
    (pid_index, doi_index) — both keyed by normalised string.
    Supports both the old single-'text' format and the new
    'abstract_text' / 'body_text' / 'full_text' format.
    """
    import csv as _csv
    _csv.field_size_limit(2 ** 31 - 1)
    pid_index: dict[str, dict] = {}
    doi_index: dict[str, dict] = {}

    def _norm_doi(doi):
        if not doi:
            return ""
        doi = doi.strip().lower()
        if doi.startswith("http"):
            idx = doi.find("/10.")
            doi = doi[idx + 1:] if idx != -1 else doi
        return doi

    # NUL-safe line generator — some PDFs contain binary/NUL bytes that
    # crash csv.DictReader; strip them line-by-line without loading the
    # full 2GB file into memory.
    def _nul_safe_lines(path):
        with open(path, "rb") as _f:
            for _line in _f:
                yield _line.replace(b"\x00", b"").decode("utf-8", errors="replace")

    for row in _csv.DictReader(_nul_safe_lines(texts_csv)):
        row = dict(row)
        # Normalise field names
        if "full_text" not in row:
            row["full_text"] = row.get("text", "")
        if "abstract_text" not in row:
            row["abstract_text"] = ""
        if "body_text" not in row:
            row["body_text"] = ""
        pid = str(row.get("primary_id") or "").strip()
        doi = _norm_doi(row.get("doi"))
        if pid:
            pid_index[pid] = row
        if doi:
            doi_index[doi] = row
    return pid_index, doi_index


def _enrich_with_full_text(
    candidate: dict,
    pid_index: dict,
    doi_index: dict,
    summarizer: "PDFSectionSummarizer | None",
    max_chars: int = 3500,
    max_snippets: int = 6,
) -> tuple[str, str]:
    """
    Return (input_text, text_source) for a candidate row using the
    two-stage section-aware pipeline:

    Stage 1 (when PDF available):
        - Detect Methods + Results sections
        - Summarize with Claude → compact structured facts (~600 chars)
        - Add Key Evidence Snippets as a safety net for anything missed

    Stage 2 (always):
        - Assemble: Title + Abstract + Structured Summary + Snippets
        - Truncate to max_chars

    Falls back to abstract_only if no PDF text is available.
    """
    def _norm_doi(doi):
        if not doi:
            return ""
        doi = doi.strip().lower()
        if doi.startswith("http"):
            idx = doi.find("/10.")
            doi = doi[idx + 1:] if idx != -1 else doi
        return doi

    pid = str(candidate.get("primary_id") or "").strip()
    doi = _norm_doi(candidate.get("doi"))

    text_row = pid_index.get(pid) or doi_index.get(doi)
    full_text = ""
    if text_row:
        full_text = text_row.get("full_text") or text_row.get("text") or ""

    title    = candidate.get("title") or (text_row or {}).get("title", "") or ""
    abstract = candidate.get("abstract") or (text_row or {}).get("abstract_text", "") or ""

    if full_text and has_full_text({"text": full_text}):
        # ── Stage 1: summarise Methods + Results ─────────────────────────────
        structured_summary = ""
        if summarizer is not None:
            structured_summary = summarizer.summarize(pid, full_text, abstract)

        # ── Stage 2: assemble full annotation input ───────────────────────────
        input_text, text_mode = build_full_annotation_input(
            title=title,
            abstract=abstract,
            structured_summary=structured_summary,
            pdf_text=full_text,
            max_chars=max_chars,
            max_snippets=max_snippets,
        )
        return input_text, text_mode

    # No PDF — abstract only
    abstract_row = {"title": title, "abstract": abstract}
    input_text = build_input_text(
        abstract_row,
        text_mode="abstract_only",
        max_chars=max_chars,
    )
    return input_text, "abstract_only"


# ── Valid label sets (must match ontology/schema exactly) ─────────────────────

VALID_DISEASE = {
    "covid_19", "influenza", "human_papillomavirus", "measles", "rubella",
    "dengue", "hepatitis_B", "tetanus", "tuberculosis", "hiv_aids", "rabies",
    "multiple_sclerosis", "melanoma", "vaccine_preventable_diseases",
}
VALID_POPULATION = {
    "adults", "elderly", "adolescents", "children", "newborn",
    "pregnant_women", "parents_caregivers", "healthcare_workers",
    "immunocompromised", "travelers", "all_age_groups",
}
VALID_TOPIC = {
    "acceptance", "coverage", "safety", "efficacy_effectiveness", "risk_factor",
    "immunogenicity", "economic_aspects", "administration", "ethical_issues",
    "modelling", "vaccination", "logistics",
}
VALID_OUTCOME = {"infection", "death", "hospitalization", "icu", "other"}
VALID_STUDY_TYPE = {
    "RCT", "cohort", "cross_sectional", "case_control",
    "case_series", "mixed_method", "qualitative",
}
VALID_REVIEW_TYPE = {
    "systematic_review", "meta_analysis",
    "rapid_review", "living_review", "umbrella_review",
}


# ── Prompt construction ───────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a biomedical annotation expert specialising in immunisation systematic reviews.
Classify and extract structured fields from the given paper input.

The input may contain:
- Title + Abstract only (for papers without a PDF)
- Title + Abstract + Structured Summary + Key Evidence Snippets (for papers with a PDF)

OUTPUT FORMAT: Respond with a single JSON object (no markdown, no explanation):

{
  "disease": "<single label or null>",
  "revised_population": ["<label>", ...],
  "revised_topic": ["<label>", ...],
  "revised_outcome": ["<label>", ...],
  "revised_study_type": ["<label>", ...],
  "revised_review_type": ["<label>", ...],
  "other_diseases": ["<label>", ...],
  "num_studies": "<integer string or null>",
  "num_participants": "<integer string or null>",
  "date_of_last_lit": "<date string or null>"
}

═══ FIELD-BY-FIELD RULES ═══

DISEASE — The single PRIMARY vaccine-preventable disease this review is about.
  STEP 1: Read the TITLE. The disease is almost always named there.
           e.g. "COVID-19 vaccine" → covid_19 | "influenza vaccination" → influenza
  STEP 2: The abstract BACKGROUND/OBJECTIVES sentence confirms it.
  STEP 3: Other diseases mentioned in passing, comparisons, or co-morbidities are NOT the primary disease.
  USE vaccine_preventable_diseases ONLY when the review explicitly covers multiple diseases equally.
  USE null when the paper is not about a vaccine-preventable disease (e.g. nicotine vaccine, allergy).
  VALID: covid_19 | influenza | human_papillomavirus | measles | rubella | dengue |
         hepatitis_B | tetanus | tuberculosis | hiv_aids | rabies |
         multiple_sclerosis | melanoma | vaccine_preventable_diseases

REVISED_POPULATION — All population groups studied (all that apply):
  adults | elderly | adolescents | children | newborn | pregnant_women |
  parents_caregivers | healthcare_workers | immunocompromised | travelers | all_age_groups
  RULE: if children + adolescents + adults + elderly are ALL present → use all_age_groups instead.
  Use elderly for adults ≥65 years. Use immunocompromised for transplant, HIV, cancer patients.
  Use travelers for travel-medicine or imported-disease contexts.

REVISED_TOPIC — Main topics covered (all that apply):
  acceptance | coverage | safety | efficacy_effectiveness | risk_factor |
  immunogenicity | economic_aspects | administration | ethical_issues |
  modelling | vaccination | logistics
  Use logistics for cold chain, supply, delivery, storage topics.

REVISED_OUTCOME — Clinical outcomes measured (all that apply):
  infection | death | hospitalization | icu | other
  RULE: only populate if efficacy_effectiveness is in revised_topic.

REVISED_STUDY_TYPE — What study designs are INCLUDED in the review (all that apply):
  RCT | cohort | cross_sectional | case_control | case_series | mixed_method | qualitative
  Only list study types explicitly mentioned as included in the review.

REVISED_REVIEW_TYPE — Type of review (all that apply):
  systematic_review | meta_analysis | rapid_review | living_review | umbrella_review
  RULE: if meta_analysis → ALWAYS also include systematic_review.
  Use rapid_review for explicitly named rapid reviews (expedited scope/timeline).
  Use living_review for continuously updated living systematic reviews.
  Use umbrella_review for reviews of other systematic reviews.

OTHER_DISEASES — Secondary diseases mentioned alongside the primary (same valid set, exclude primary).

NUM_STUDIES — Total number of studies INCLUDED in the final review (after screening).
  Look for: "X studies were included", "included X studies", "X studies met inclusion criteria"
  Do NOT count: studies screened, studies excluded, sub-group analyses.
  Return as plain integer string e.g. "42", or null if not stated.

NUM_PARTICIPANTS — Total participants across ALL included studies combined.
  Look for: "total of X participants", "X patients across studies", combined N.
  Return as plain integer string without commas e.g. "15420", or null if not stated.

DATE_OF_LAST_LIT — Date the literature SEARCH was last run (NOT publication date, NOT study dates).
  Look for phrases: "searched until [date]", "last searched [date]", "search date: [date]",
                    "up to [date]", "through [date]", "databases searched on [date]".
  This appears in the METHODS / SEARCH STRATEGY section.
  Return exactly as written in the text e.g. "March 2021", "15 March 2021", "2021", or null.

GENERAL RULES:
- Use ONLY the labels listed above. Never invent new labels.
- Return empty list [] when no labels apply (not null).
- disease and extraction fields use null when not found.
- other_diseases must NOT repeat the primary disease value.
"""


def _few_shot_examples(gold_rows: list[dict]) -> str:
    """
    Build a few-shot block from diverse gold examples.

    Selection strategy (up to 6 examples):
    1. Always include a covid_19 example with non-null date + num_studies (most common disease)
    2. Cover as many different diseases as possible
    3. Prefer examples that have non-null date_of_last_lit AND num_studies (richer signal)
    4. Prefer examples where input_text is available
    """
    def _has_rich_labels(row):
        labels = row.get("labels") or {}
        return bool(labels.get("date_of_last_lit") and labels.get("num_studies"))

    def _has_input(row):
        return bool((row.get("input_text") or "").strip())

    # Score each row: rich labels + has input = better example
    def _score(row):
        return int(_has_rich_labels(row)) * 2 + int(_has_input(row))

    # Sort by score descending
    sorted_rows = sorted(gold_rows, key=_score, reverse=True)

    selected = []
    seen_diseases: set = set()

    # Pass 1: ensure covid_19 is represented (it's the most common disease — ~60% of errors)
    for row in sorted_rows:
        disease = (row.get("labels") or {}).get("disease")
        if disease == "covid_19" and _has_rich_labels(row) and _has_input(row):
            selected.append(row)
            seen_diseases.add("covid_19")
            break

    # Pass 2: fill up to 6 with diverse diseases, preferring richer examples
    for row in sorted_rows:
        if len(selected) >= 6:
            break
        disease = (row.get("labels") or {}).get("disease")
        if disease not in seen_diseases and _has_input(row):
            selected.append(row)
            seen_diseases.add(disease)

    # Fallback
    if len(selected) < 2:
        selected = sorted_rows[:6]

    blocks = []
    for row in selected:
        labels = row.get("labels") or {}
        example_output = {
            "disease": labels.get("disease"),
            "revised_population": labels.get("revised_population") or [],
            "revised_topic": labels.get("revised_topic") or [],
            "revised_outcome": labels.get("revised_outcome") or [],
            "revised_study_type": labels.get("revised_study_type") or [],
            "revised_review_type": labels.get("revised_review_type") or [],
            "other_diseases": [d for d in (labels.get("other_diseases") or []) if d != labels.get("disease")],
            "num_studies": str(labels["num_studies"]) if labels.get("num_studies") else None,
            "num_participants": str(labels["num_participants"]) if labels.get("num_participants") else None,
            "date_of_last_lit": labels.get("date_of_last_lit"),
        }
        text = (row.get("input_text") or "").strip()[:600]
        blocks.append(f"INPUT:\n{text}\n\nOUTPUT:\n{json.dumps(example_output, ensure_ascii=False)}")

    return "\n\n---\n\n".join(blocks)


# ── Label validation / cleaning ───────────────────────────────────────────────

def _clean_labels(raw: dict, title: str = "", abstract: str = "") -> dict:
    """Validate and sanitise a raw LLM-generated label dict."""
    # Trust the LLM's disease prediction — title-based keyword matching was
    # evaluated against 50 gold labels and scored only 2/50 (4%) accuracy
    # because many gold labels reflect the Cochrane series topic, not the
    # individual paper title.  The LLM sees the abstract + full-text summary
    # and achieves better recall despite the noisy full-text context.
    llm_disease = raw.get("disease")
    disease = llm_disease if llm_disease in VALID_DISEASE else None

    def _filter(values, valid_set):
        if not isinstance(values, list):
            return []
        return [v for v in values if isinstance(v, str) and v in valid_set]

    revised_population = _filter(raw.get("revised_population"), VALID_POPULATION)
    revised_topic = _filter(raw.get("revised_topic"), VALID_TOPIC)
    revised_outcome = _filter(raw.get("revised_outcome"), VALID_OUTCOME)
    revised_study_type = _filter(raw.get("revised_study_type"), VALID_STUDY_TYPE)
    revised_review_type = _filter(raw.get("revised_review_type"), VALID_REVIEW_TYPE)

    # Enforce: meta_analysis implies systematic_review
    if "meta_analysis" in revised_review_type and "systematic_review" not in revised_review_type:
        revised_review_type.append("systematic_review")

    other_diseases = _filter(raw.get("other_diseases"), VALID_DISEASE)
    # Don't repeat primary disease in other_diseases
    other_diseases = [d for d in other_diseases if d != disease]

    def _extract_int_str(val):
        if val is None:
            return None
        s = str(val).strip().replace(",", "").replace(".", "")
        return s if s.isdigit() else None

    num_studies = _extract_int_str(raw.get("num_studies"))
    num_participants = _extract_int_str(raw.get("num_participants"))
    date_of_last_lit = raw.get("date_of_last_lit")
    if date_of_last_lit is not None:
        date_of_last_lit = str(date_of_last_lit).strip() or None

    return {
        "disease": disease,
        "revised_population": revised_population,
        "revised_topic": revised_topic,
        "revised_outcome": revised_outcome,
        "revised_study_type": revised_study_type,
        "revised_review_type": revised_review_type,
        "other_diseases": other_diseases,
        "num_studies": num_studies,
        "num_participants": num_participants,
        "date_of_last_lit": date_of_last_lit,
    }


def _has_signal(labels: dict) -> bool:
    """Return True if the label set has at least one meaningful annotation."""
    return bool(
        labels.get("disease")
        or labels.get("revised_review_type")
        or labels.get("revised_topic")
        or labels.get("revised_population")
    )


# ── Annotation call ───────────────────────────────────────────────────────────

def _annotate_one(
    client,           # anthropic.Anthropic OR OllamaClientWrapper
    row: dict,
    few_shot_block: str,
    model: str,
    max_retries: int = 3,
) -> dict | None:
    input_text = (row.get("input_text") or "").strip()
    if not input_text:
        return None

    # Title and abstract used for rule-based disease override
    title    = str(row.get("title") or "")
    abstract = str(row.get("abstract") or "")

    # Use up to 3000 chars — enough to include evidence snippets from full text.
    # (abstract alone is typically 1500–2500 chars; snippets add ~500 more)
    user_message = f"{few_shot_block}\n\n---\n\nINPUT:\n{input_text[:3000]}\n\nOUTPUT:"

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            raw_text = response.content[0].text.strip()
            # Strip markdown code fences if present
            if raw_text.startswith("```"):
                raw_text = raw_text.split("```")[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]
                raw_text = raw_text.strip()
            raw_labels = json.loads(raw_text)
            return _clean_labels(raw_labels, title=title, abstract=abstract)
        except json.JSONDecodeError:
            if attempt < max_retries - 1:
                time.sleep(1.0)
                continue
            return None
        except Exception as exc:
            exc_str = str(exc).lower()
            # Handle rate limiting from either Anthropic or Ollama
            if "rate" in exc_str or "429" in exc_str or "too many" in exc_str:
                wait = 30 * (attempt + 1)
                print(f"  Rate limited — waiting {wait}s …", flush=True)
                time.sleep(wait)
            # Handle transient server / connection errors
            elif "500" in exc_str or "502" in exc_str or "503" in exc_str or "connect" in exc_str:
                if attempt < max_retries - 1:
                    time.sleep(5 * (attempt + 1))
                    continue
                print(f"  Server error after {max_retries} attempts: {exc}", flush=True)
                return None
            else:
                if attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                    continue
                print(f"  Failed after {max_retries} attempts: {exc}", flush=True)
                return None
    return None


# ── Candidates loading ────────────────────────────────────────────────────────

def _load_candidates_from_jsonl(path: str | Path) -> list[dict]:
    rows = load_jsonl(path)
    return [r for r in rows if (r.get("input_text") or "").strip()]


def _load_candidates_from_table(table_name: str, limit: int | None = None) -> list[dict]:
    """Load candidates from all_db using the Flask app context."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app import app  # noqa: PLC0415
    from src.Services.annotations.AnnotationInferenceService import AnnotationInferenceService  # noqa: PLC0415

    with app.app_context():
        service = AnnotationInferenceService()
        from sqlalchemy import text as sqla_text
        limit_clause = f"LIMIT {limit}" if limit else ""
        query = sqla_text(f'SELECT primary_id, doi, title, abstract, journal, year, source FROM "{table_name}" ORDER BY primary_id ASC {limit_clause}')
        with service.engine.connect() as conn:
            db_rows = [dict(r) for r in conn.execute(query).mappings().all()]

    candidates = []
    for row in db_rows:
        input_text = build_input_text(
            row,
            text_mode="title_abstract",
            max_chars=1200,
        )
        if not input_text:
            continue
        candidates.append({
            "primary_id": row.get("primary_id"),
            "doi": str(row.get("doi") or "").strip(),
            "title": str(row.get("title") or "").strip() or None,
            "abstract": str(row.get("abstract") or "").strip() or None,
            "journal": str(row.get("journal") or "").strip() or None,
            "year": str(row.get("year") or "").strip() or None,
            "source": str(row.get("source") or "").strip() or None,
            "input_text": input_text,
        })
    return candidates


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _load_done_ids(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                pid = str(record.get("example_id") or record.get("primary_id") or "").strip()
                if pid:
                    done.add(pid)
            except json.JSONDecodeError:
                continue
    return done


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate LLM silver labels for PubMedBERT training.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--candidates", help="Candidates JSONL (from --export-only run).")
    source.add_argument("--table", help="all_db table name (requires Flask app context).")
    parser.add_argument("--texts", default=None,
                        help="Document-backed training texts CSV with full PDF text "
                             "(output of ExportDocumentBackedAnnotationTexts). "
                             "When provided, papers with PDFs use hybrid_review_focused "
                             "mode (abstract + evidence snippets); others fall back to abstract_only.")
    parser.add_argument("--output", required=True, help="Output silver-labels JSONL path.")
    parser.add_argument("--gold-examples", required=True, help="Gold JSONL for few-shot examples.")
    parser.add_argument("--model", default="claude-haiku-4-5", help="Claude model ID.")
    parser.add_argument("--max-examples", type=int, default=None, help="Cap on total papers to annotate.")
    parser.add_argument("--max-input-chars", type=int, default=3000,
                        help="Max characters of input text sent to Claude per paper (default: 3000).")
    parser.add_argument("--max-snippets", type=int, default=6,
                        help="Max evidence snippets appended as safety net (default: 6).")
    parser.add_argument("--summary-cache", default=None,
                        help="JSONL cache file for section summaries. "
                             "Summaries are generated once and reused on subsequent runs. "
                             "Default: <output>.summaries.jsonl next to --output.")
    parser.add_argument("--no-summarize", action="store_true", default=False,
                        help="Skip the section summarisation stage; use snippets only.")
    parser.add_argument("--skip-no-signal", action="store_true", default=True,
                        help="Skip rows where LLM produced no useful labels (default: True).")
    parser.add_argument("--api-key", default=None, help="Anthropic API key (overrides ANTHROPIC_API_KEY env var).")
    parser.add_argument("--table-limit", type=int, default=None, help="Row cap when using --table mode.")
    # ── Ollama (free local inference — no API key required) ───────────────────
    parser.add_argument("--ollama", action="store_true", default=False,
                        help="Use a local Ollama model instead of the Anthropic API. "
                             "No API key required. Recommended model: gemma3:12b.")
    parser.add_argument("--ollama-model", default="gemma3:12b",
                        help="Ollama model tag to use with --ollama. Default: gemma3:12b")
    parser.add_argument("--ollama-url", default="http://localhost:11434",
                        help="Ollama server base URL. Default: http://localhost:11434")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # ── Build inference client (Anthropic API or local Ollama) ───────────────
    if args.ollama:
        from annotation_modeling.ollama_compat import OllamaClientWrapper, check_ollama
        check_ollama(model=args.ollama_model, base_url=args.ollama_url)
        client = OllamaClientWrapper(model=args.ollama_model, base_url=args.ollama_url)
        effective_model = args.ollama_model
        print(f"Using local Ollama model: {args.ollama_model}", flush=True)
    else:
        if _anthropic is None:
            raise SystemExit("anthropic package not installed. Run: pip install anthropic")
        api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise SystemExit(
                "Set ANTHROPIC_API_KEY or pass --api-key.\n"
                "Or run with --ollama to use a free local model (no API key needed).\n"
                "Example: --ollama --ollama-model gemma3:12b"
            )
        client = _anthropic.Anthropic(api_key=api_key)
        effective_model = args.model
        print(f"Using Anthropic model: {effective_model}", flush=True)

    gold_rows = load_jsonl(args.gold_examples)
    few_shot_block = _few_shot_examples(gold_rows)

    # ── Load full-text index (optional) ───────────────────────────────────────
    pid_index: dict = {}
    doi_index: dict = {}
    if args.texts:
        print(f"Loading document-backed texts from {args.texts} …", flush=True)
        pid_index, doi_index = _load_texts_index(args.texts)
        print(f"  texts index: {len(pid_index):,} by primary_id, {len(doi_index):,} by DOI", flush=True)
    else:
        print("No --texts provided — will use abstract_only for all candidates.", flush=True)

    # ── Initialise section summariser ─────────────────────────────────────────
    summarizer = None
    if (pid_index or doi_index) and not args.no_summarize:
        cache_path = args.summary_cache or str(Path(args.output).with_suffix("")) + ".summaries.jsonl"
        summarizer = PDFSectionSummarizer(
            client=client,
            model=effective_model,
            cache_path=cache_path,
            max_section_chars=12_000,
        )
        print(f"Section summariser ready. Cache: {cache_path} "
              f"({summarizer.cache_size:,} already cached)", flush=True)
    elif args.no_summarize:
        print("Summarisation disabled (--no-summarize) — using snippets only.", flush=True)

    print("Loading candidates …", flush=True)
    if args.candidates:
        candidates = _load_candidates_from_jsonl(args.candidates)
    else:
        candidates = _load_candidates_from_table(args.table, limit=args.table_limit)

    if args.max_examples:
        candidates = candidates[: args.max_examples]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_done_ids(output_path)

    pending = [r for r in candidates if str(r.get("primary_id") or "").strip() not in done_ids]
    total = len(pending)
    already_done = len(candidates) - total
    print(f"Candidates: {len(candidates):,} total | {already_done:,} already done | {total:,} to annotate", flush=True)

    # Count how many will use full text vs abstract only
    if pid_index or doi_index:
        n_fulltext = sum(
            1 for r in pending
            if (pid_index.get(str(r.get("primary_id") or "")) or
                doi_index.get((r.get("doi") or "").strip().lower()))
        )
        print(f"  {n_fulltext:,} will use full-text (hybrid), {total - n_fulltext:,} abstract-only", flush=True)

    success = already_done
    skipped = 0
    failed = 0
    n_fulltext_used = 0
    n_abstract_only = 0

    with output_path.open("a", encoding="utf-8") as out_handle:
        for i, row in enumerate(pending, 1):
            # Build the richest available input text (two-stage pipeline)
            input_text, text_source = _enrich_with_full_text(
                row, pid_index, doi_index,
                summarizer=summarizer,
                max_chars=args.max_input_chars,
                max_snippets=args.max_snippets,
            )
            row = {**row, "input_text": input_text}

            if text_source != "abstract_only":
                n_fulltext_used += 1
            else:
                n_abstract_only += 1

            labels = _annotate_one(client, row, few_shot_block, effective_model)
            pid = str(row.get("primary_id") or "").strip()

            if labels is None:
                failed += 1
                if i % 50 == 0 or i == total:
                    print(json.dumps({"processed": i, "total": total, "success": success,
                                      "skipped": skipped, "failed": failed,
                                      "fulltext": n_fulltext_used, "abstract_only": n_abstract_only}), flush=True)
                continue

            if args.skip_no_signal and not _has_signal(labels):
                skipped += 1
                if i % 50 == 0 or i == total:
                    print(json.dumps({"processed": i, "total": total, "success": success,
                                      "skipped": skipped, "failed": failed,
                                      "fulltext": n_fulltext_used, "abstract_only": n_abstract_only}), flush=True)
                continue

            record = {
                "example_id": pid,
                "primary_id": row.get("primary_id"),
                "doi": row.get("doi"),
                "title": row.get("title"),
                "journal": row.get("journal"),
                "year": row.get("year"),
                "source": row.get("source"),
                "input_text": input_text,
                "text_source": text_source,   # "hybrid_review_focused" or "abstract_only"
                "labels": labels,
                "silver_label_model": effective_model,
            }
            out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_handle.flush()
            success += 1

            if i % 50 == 0 or i == total:
                print(json.dumps({"processed": i, "total": total, "success": success,
                                  "skipped": skipped, "failed": failed,
                                  "fulltext": n_fulltext_used, "abstract_only": n_abstract_only}), flush=True)

            # Gentle rate-limit courtesy delay
            time.sleep(0.05)

    report = {
        "status": "success",
        "output_path": str(output_path.resolve()),
        "texts_csv": args.texts,
        "total_candidates": len(candidates),
        "already_done_before_run": already_done,
        "processed_this_run": total,
        "success": success,
        "skipped_no_signal": skipped,
        "failed": failed,
        "fulltext_used": n_fulltext_used,
        "abstract_only_used": n_abstract_only,
        "model": args.model,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
