from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from annotation_modeling.annotation_validation import extract_doi_tokens
from annotation_modeling.extraction import (
    extract_date_of_last_lit,
    extract_num_participants,
    extract_num_studies,
    normalize_date_of_last_lit,
    normalize_num_participants,
    normalize_num_studies,
)
from annotation_modeling.ontology import normalize_task_label
from annotation_modeling.schema import CORE_TASKS, EXTRACTION_TASK_NAMES, PRIMARY_SEMANTIC_TASK_NAMES
from annotation_modeling.text_representation import build_input_text, infer_text_source
from annotation_modeling.weak_supervision import infer_weak_labels


SUPPORT_UNLABELED = "unlabeled"
SUPPORT_ABSTRACT = "abstract_supported"
SUPPORT_FULLTEXT_ONLY = "full_text_only"
SUPPORT_UNSUPPORTED = "unsupported"


def load_text_index(texts_path: str | Path) -> dict[str, dict[str, Any]]:
    csv.field_size_limit(sys.maxsize)
    with Path(texts_path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        for doi in extract_doi_tokens(row.get("doi")):
            index[doi] = row
    return index


def _normalize_gold_value(task_name: str, value: Any) -> Any:
    if task_name == "num_studies":
        return normalize_num_studies(value)
    if task_name == "num_participants":
        return normalize_num_participants(value)
    if task_name == "date_of_last_lit":
        return normalize_date_of_last_lit(value)
    if task_name in (PRIMARY_SEMANTIC_TASK_NAMES - {"disease"}) | {"other_diseases"} and not isinstance(value, list):
        normalized_parts = [part.strip() for part in str(value or "").split(",") if part.strip() and part.strip() != "NA"]
        return normalize_task_label(task_name, normalized_parts)
    return normalize_task_label(task_name, value)


def _normalize_prediction_value(task_name: str, value: Any) -> Any:
    return _normalize_gold_value(task_name, value)


def _extract_structured_value(task_name: str, text: str) -> str | None:
    if task_name == "num_studies":
        return extract_num_studies(text)
    if task_name == "num_participants":
        return extract_num_participants(text)
    if task_name == "date_of_last_lit":
        return extract_date_of_last_lit(text)
    return None


def _semantic_supported(task_name: str, gold_value: Any, predicted_value: Any) -> bool:
    normalized_gold = _normalize_gold_value(task_name, gold_value)
    normalized_pred = _normalize_prediction_value(task_name, predicted_value)
    if task_name in PRIMARY_SEMANTIC_TASK_NAMES - {"disease"}:
        gold_set = set(normalized_gold or [])
        pred_set = set(normalized_pred or [])
        return bool(gold_set) and gold_set.issubset(pred_set)
    return normalized_gold is not None and normalized_gold == normalized_pred


def _structured_support_status(task_name: str, gold_value: Any, abstract_text: str, hybrid_text: str) -> tuple[str, Any, Any]:
    normalized_gold = _normalize_gold_value(task_name, gold_value)
    if not normalized_gold:
        return SUPPORT_UNLABELED, None, None
    abstract_pred = _normalize_prediction_value(task_name, _extract_structured_value(task_name, abstract_text))
    hybrid_pred = _normalize_prediction_value(task_name, _extract_structured_value(task_name, hybrid_text))
    if abstract_pred == normalized_gold:
        return SUPPORT_ABSTRACT, abstract_pred, hybrid_pred
    if hybrid_pred == normalized_gold:
        return SUPPORT_FULLTEXT_ONLY, abstract_pred, hybrid_pred
    return SUPPORT_UNSUPPORTED, abstract_pred, hybrid_pred


def _semantic_support_status(task_name: str, gold_value: Any, abstract_text: str, hybrid_text: str) -> tuple[str, Any, Any]:
    normalized_gold = _normalize_gold_value(task_name, gold_value)
    if task_name in PRIMARY_SEMANTIC_TASK_NAMES - {"disease"}:
        if not normalized_gold:
            return SUPPORT_UNLABELED, [], []
    elif not normalized_gold:
        return SUPPORT_UNLABELED, None, None

    abstract_pred = infer_weak_labels(abstract_text).labels.get(task_name)
    hybrid_pred = infer_weak_labels(hybrid_text).labels.get(task_name)
    if _semantic_supported(task_name, normalized_gold, abstract_pred):
        return SUPPORT_ABSTRACT, _normalize_prediction_value(task_name, abstract_pred), _normalize_prediction_value(task_name, hybrid_pred)
    if _semantic_supported(task_name, normalized_gold, hybrid_pred):
        return SUPPORT_FULLTEXT_ONLY, _normalize_prediction_value(task_name, abstract_pred), _normalize_prediction_value(task_name, hybrid_pred)
    return SUPPORT_UNSUPPORTED, _normalize_prediction_value(task_name, abstract_pred), _normalize_prediction_value(task_name, hybrid_pred)


def analyze_text_source_row(normalized_row: dict[str, Any], text_row: dict[str, Any]) -> dict[str, Any]:
    abstract_text = build_input_text(text_row, text_mode="title_abstract", max_chars=2500, max_evidence_snippets=0)
    hybrid_text = build_input_text(text_row, text_mode="hybrid_review_focused", max_chars=2500, max_evidence_snippets=8)

    task_results: dict[str, dict[str, Any]] = {}
    for task in CORE_TASKS:
        gold_value = normalized_row.get(task.name)
        if task.name in EXTRACTION_TASK_NAMES:
            status, abstract_pred, hybrid_pred = _structured_support_status(task.name, gold_value, abstract_text, hybrid_text)
        else:
            status, abstract_pred, hybrid_pred = _semantic_support_status(task.name, gold_value, abstract_text, hybrid_text)
        task_results[task.name] = {
            "support_status": status,
            "gold_value": _normalize_gold_value(task.name, gold_value),
            "abstract_prediction": abstract_pred,
            "hybrid_prediction": hybrid_pred,
        }

    return {
        "example_id": str(normalized_row.get("x") or "").strip() or None,
        "doi": str(normalized_row.get("doi") or "").strip() or None,
        "text_source": infer_text_source(text_row),
        "has_resolved_text": bool(infer_text_source(text_row) != "title_abstract"),
        "abstract_char_count": len((text_row.get("abstract") or "").strip()),
        "hybrid_input_char_count": len(hybrid_text),
        "task_results": task_results,
    }


def analyze_text_source_coverage(
    normalized_rows: list[dict[str, Any]],
    text_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    missing_text_rows: list[str] = []
    task_counters: dict[str, Counter[str]] = {task.name: Counter() for task in CORE_TASKS}

    for row in normalized_rows:
        doi = str(row.get("doi") or "").strip()
        text_row = None
        for token in extract_doi_tokens(doi):
            text_row = text_index.get(token)
            if text_row:
                break
        if not text_row:
            missing_text_rows.append(doi)
            continue
        analyzed = analyze_text_source_row(row, text_row)
        rows.append(analyzed)
        for task_name, result in analyzed["task_results"].items():
            task_counters[task_name][result["support_status"]] += 1

    task_summary: dict[str, dict[str, Any]] = {}
    for task_name, counter in task_counters.items():
        labeled_total = sum(counter[status] for status in (SUPPORT_ABSTRACT, SUPPORT_FULLTEXT_ONLY, SUPPORT_UNSUPPORTED))
        task_summary[task_name] = {
            "abstract_supported": counter[SUPPORT_ABSTRACT],
            "full_text_only": counter[SUPPORT_FULLTEXT_ONLY],
            "unsupported": counter[SUPPORT_UNSUPPORTED],
            "unlabeled": counter[SUPPORT_UNLABELED],
            "labeled_total": labeled_total,
            "abstract_supported_rate": (counter[SUPPORT_ABSTRACT] / labeled_total) if labeled_total else None,
            "full_text_only_rate": (counter[SUPPORT_FULLTEXT_ONLY] / labeled_total) if labeled_total else None,
            "unsupported_rate": (counter[SUPPORT_UNSUPPORTED] / labeled_total) if labeled_total else None,
        }

    return {
        "status": "success",
        "rows_analyzed": len(rows),
        "missing_text_count": len(missing_text_rows),
        "missing_text_dois": missing_text_rows[:200],
        "task_summary": task_summary,
        "row_diagnostics": rows,
    }
