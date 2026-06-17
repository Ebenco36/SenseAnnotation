from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from annotation_modeling.ontology import normalize_task_label


MISSING_TOKENS = {"", "NA", "N/A", "null", "None"}
REQUIRED_COLUMNS = {
    "x",
    "doi",
    "disease",
    "population",
    "revised_population",
    "outcome",
    "revised_outcome",
    "topic",
    "revised_topic",
    "study_type",
    "revised_study_type",
    "review_type",
    "revised_review_type",
    "num_studies",
    "num_participants",
    "date_of_last_lit",
    "other_diseases",
}
ALLOWED_MULTI_LABELS = {
    "revised_population": {
        "adults",
        "adolescents",
        "all_age_groups",
        "caregivers",
        "children",
        "healthcare_workers",
        "immunocompromised",
        "newborn",
        "parents_caregivers",
        "pregnant_women",
    },
    "revised_outcome": {
        "death",
        "hospitalization",
        "icu",
        "infection",
        "other",
    },
    "revised_topic": {
        "acceptance",
        "administration",
        "coverage",
        "economic_aspects",
        "efficacy_effectiveness",
        "ethical_issues",
        "immunogenicity",
        "modelling",
        "risk_factor",
        "safety",
        "vaccination",
    },
    "revised_study_type": {
        "RCT",
        "case_control",
        "case_series",
        "cohort",
        "cross_sectional",
        "mixed_method",
        "qualitative",
    },
    "revised_review_type": {
        "meta_analysis",
        "systematic_review",
    },
}


def normalize_scalar(value: Any) -> str | None:
    text = str(value or "").strip()
    return None if text in MISSING_TOKENS else text


def split_labels(value: Any) -> list[str]:
    normalized = normalize_scalar(value)
    if normalized is None:
        return []
    return [part.strip() for part in normalized.split(",") if part.strip() and part.strip() not in MISSING_TOKENS]


def extract_doi_tokens(value: Any) -> list[str]:
    raw = str(value or "").strip().lower()
    if not raw:
        return []
    parts = re.split(r"[;,|\n]+", raw)
    tokens: list[str] = []
    seen: set[str] = set()
    for part in parts:
        token = re.sub(r"^doi:\s*", "", part.strip(), flags=re.IGNORECASE)
        token = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", token, flags=re.IGNORECASE)
        token = token.strip().rstrip(".,;:")
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def normalize_integer_like(value: Any) -> tuple[str | None, list[str]]:
    warnings: list[str] = []
    normalized = normalize_scalar(value)
    if normalized is None:
        return None, warnings
    compact = re.sub(r"[,\s]", "", normalized)
    if re.fullmatch(r"\d+", compact):
        return str(int(compact)), warnings
    warnings.append(f"non_canonical_numeric:{normalized}")
    return normalized, warnings


def normalize_date_like(value: Any) -> tuple[str | None, list[str]]:
    warnings: list[str] = []
    normalized = normalize_scalar(value)
    if normalized is None:
        return None, warnings
    text = re.sub(r"\s+", " ", normalized).strip()

    if re.fullmatch(r"\d{4}", text):
        return text, warnings
    if re.fullmatch(r"\d{4}-\d{2}", text):
        return text, warnings
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text, warnings
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", text):
        warnings.append(f"ambiguous_numeric_date:{text}")
        return text, warnings

    for fmt, out_fmt in (
        ("%d %B %Y", "%Y-%m-%d"),
        ("%d %b %Y", "%Y-%m-%d"),
        ("%B %Y", "%Y-%m"),
        ("%b %Y", "%Y-%m"),
    ):
        try:
            parsed = datetime.strptime(text, fmt)
            return parsed.strftime(out_fmt), warnings
        except ValueError:
            continue

    warnings.append(f"non_canonical_date:{text}")
    return text, warnings


def normalize_annotation_row(row: dict[str, Any]) -> tuple[dict[str, Any], list[str], list[str]]:
    cleaned = dict(row)
    errors: list[str] = []
    warnings: list[str] = []

    doi_tokens = extract_doi_tokens(row.get("doi"))
    if not doi_tokens:
        errors.append("missing_or_invalid_doi")
    cleaned["doi"] = "; ".join(doi_tokens) if doi_tokens else normalize_scalar(row.get("doi"))

    disease = normalize_task_label("disease", normalize_scalar(row.get("disease")))
    cleaned["disease"] = disease
    if disease is None:
        errors.append("missing_disease")

    for task_name, allowed in ALLOWED_MULTI_LABELS.items():
        labels = split_labels(row.get(task_name))
        normalized_labels = normalize_task_label(task_name, labels)
        normalized_labels = normalized_labels or []
        unknown = [label for label in normalized_labels if label not in allowed]
        if unknown:
            errors.append(f"{task_name}:unknown_labels:{','.join(sorted(unknown))}")
        cleaned[task_name] = ", ".join(normalized_labels) if normalized_labels else "NA"

    other_diseases = normalize_task_label("other_diseases", split_labels(row.get("other_diseases"))) or []
    cleaned["other_diseases"] = ", ".join(other_diseases) if other_diseases else ""

    num_studies, numeric_warnings = normalize_integer_like(row.get("num_studies"))
    cleaned["num_studies"] = num_studies or ""
    warnings.extend(f"num_studies:{item}" for item in numeric_warnings)

    num_participants, participant_warnings = normalize_integer_like(row.get("num_participants"))
    cleaned["num_participants"] = num_participants or ""
    warnings.extend(f"num_participants:{item}" for item in participant_warnings)

    date_of_last_lit, date_warnings = normalize_date_like(row.get("date_of_last_lit"))
    cleaned["date_of_last_lit"] = date_of_last_lit or ""
    warnings.extend(f"date_of_last_lit:{item}" for item in date_warnings)

    for passthrough in {"population", "outcome", "topic", "study_type", "review_type"}:
        cleaned[passthrough] = normalize_scalar(row.get(passthrough)) or ""
    cleaned["x"] = normalize_scalar(row.get("x")) or ""

    return cleaned, errors, warnings


def load_annotation_csv(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    source = Path(path)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_columns = sorted(REQUIRED_COLUMNS.difference(fieldnames))
        rows = list(reader)
    return rows, missing_columns
