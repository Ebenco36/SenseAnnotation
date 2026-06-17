"""
Maps internal training field names (revised_* prefix) to the public API contract.

Training data and model internals use: revised_population, revised_topic, etc.
The service API exposes:           population, topic, etc.
"""
from __future__ import annotations

# Internal key → public API key
_REVISED_TO_PUBLIC: dict[str, str] = {
    "revised_population": "population",
    "revised_topic":      "topic",
    "revised_outcome":    "outcome",
    "revised_study_type": "study_type",
    "revised_review_type": "review_type",
}

# Inverse: public key → internal key (for any reverse lookup needed)
_PUBLIC_TO_REVISED: dict[str, str] = {v: k for k, v in _REVISED_TO_PUBLIC.items()}


def clean_payload(normalized_payload: dict) -> dict:
    """Strip revised_ prefix from field names for the public API contract.

    Input:  {"revised_population": [...], "disease": "influenza", ...}
    Output: {"population": [...],         "disease": "influenza", ...}
    """
    result: dict = {}
    for key, value in normalized_payload.items():
        public_key = _REVISED_TO_PUBLIC.get(key, key)
        result[public_key] = value
    return result
