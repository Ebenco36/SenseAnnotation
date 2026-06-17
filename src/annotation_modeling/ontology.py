from __future__ import annotations

from annotation_modeling.io_utils import ensure_serializable_label_list


DISEASE_ALIASES = {
    "human_papillomavirus_hpv": "human_papillomavirus",
    "vaccine-preventable diseases": "vaccine_preventable_diseases",
    "vaccine preventable diseases": "vaccine_preventable_diseases",
}


def normalize_disease_label(label: str | None) -> str | None:
    if label is None:
        return None
    normalized = str(label).strip()
    if not normalized:
        return None
    return DISEASE_ALIASES.get(normalized, normalized)


def normalize_multilabel(task_name: str, labels: list[str] | None) -> list[str]:
    if task_name == "other_diseases":
        normalized = ensure_serializable_label_list(
            [normalize_disease_label(label) or "" for label in (labels or [])]
        )
    else:
        normalized = ensure_serializable_label_list(labels or [])
    if task_name == "revised_review_type" and "meta_analysis" in normalized and "systematic_review" not in normalized:
        normalized.append("systematic_review")
    return normalized


def normalize_task_label(task_name: str, labels):
    if task_name == "disease":
        return normalize_disease_label(labels)
    if isinstance(labels, list):
        return normalize_multilabel(task_name, labels)
    return labels


def project_prediction_payload(normalized_payload: dict | None) -> dict | None:
    if not normalized_payload:
        return normalized_payload

    projected = {}
    for task_name, value in normalized_payload.items():
        projected[task_name] = normalize_task_label(task_name, value)
    return projected
