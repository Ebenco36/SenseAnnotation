#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


DISEASE_RULES = {
    "covid": "covid_19",
    "sars-cov-2": "covid_19",
    "hpv": "human_papillomavirus",
    "papillomavirus": "human_papillomavirus",
    "influenza": "influenza",
    "measles": "measles",
    "dengue": "dengue",
    "hepatitis b": "hepatitis_B",
    "tetanus": "tetanus",
}


TOPIC_RULES = {
    "acceptance": "acceptance",
    "uptake": "coverage",
    "coverage": "coverage",
    "cost": "economic_aspects",
    "economic": "economic_aspects",
    "safety": "safety",
    "adverse": "safety",
    "effectiveness": "efficacy_effectiveness",
    "efficacy": "efficacy_effectiveness",
    "risk factor": "risk_factor",
}


POPULATION_RULES = {
    "adult": "adults",
    "adolescent": "adolescents",
    "child": "children",
    "children": "children",
    "pregnant": "pregnant_women",
    "caregiver": "parents_caregivers",
    "parent": "parents_caregivers",
    "healthcare worker": "healthcare_workers",
}


def _contains_any(text: str, mapping: dict[str, str]) -> list[str]:
    found = []
    lowered = text.lower()
    for needle, label in mapping.items():
        if needle in lowered and label not in found:
            found.append(label)
    return found


def _predict_row(row: dict) -> dict:
    text = (row.get("input_text") or "").strip()
    if not text:
        return {
            "primary_id": row["primary_id"],
            "doi": row.get("doi"),
            "prediction_status": "abstained",
            "overall_confidence": 0.0,
            "abstained": True,
            "raw_payload": {"reason": "empty input"},
            "normalized_payload": None,
            "labels": [],
        }

    disease_labels = _contains_any(text, DISEASE_RULES)
    topic_labels = _contains_any(text, TOPIC_RULES)
    population_labels = _contains_any(text, POPULATION_RULES)

    if not disease_labels and not topic_labels and not population_labels:
        return {
            "primary_id": row["primary_id"],
            "doi": row.get("doi"),
            "prediction_status": "abstained",
            "overall_confidence": 0.0,
            "abstained": True,
            "raw_payload": {"reason": "no baseline rule matched"},
            "normalized_payload": None,
            "labels": [],
        }

    labels = []
    normalized_payload = {}

    if disease_labels:
        normalized_payload["disease"] = disease_labels[0]
        labels.append(
            {
                "task_name": "disease",
                "label_value": disease_labels[0],
                "label_confidence": 0.55,
                "rank": 1,
                "is_positive": True,
            }
        )

    if topic_labels:
        normalized_payload["revised_topic"] = topic_labels
        for rank, label in enumerate(topic_labels, start=1):
            labels.append(
                {
                    "task_name": "revised_topic",
                    "label_value": label,
                    "label_confidence": 0.5,
                    "rank": rank,
                    "is_positive": True,
                }
            )

    if population_labels:
        normalized_payload["revised_population"] = population_labels
        for rank, label in enumerate(population_labels, start=1):
            labels.append(
                {
                    "task_name": "revised_population",
                    "label_value": label,
                    "label_confidence": 0.5,
                    "rank": rank,
                    "is_positive": True,
                }
            )

    return {
        "primary_id": row["primary_id"],
        "doi": row.get("doi"),
        "prediction_status": "predicted",
        "overall_confidence": 0.55,
        "abstained": False,
        "raw_payload": {"predictor": "baseline_rules_v1"},
        "normalized_payload": normalized_payload,
        "labels": labels,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Baseline predictor for exported annotation candidates.")
    parser.add_argument("--input", required=True, help="Candidate JSONL export from the application.")
    parser.add_argument("--output", required=True, help="Prediction JSONL output.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    abstained = 0

    with input_path.open("r", encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as destination:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            prediction = _predict_row(row)
            if prediction.get("abstained"):
                abstained += 1
            processed += 1
            destination.write(json.dumps(prediction, ensure_ascii=True) + "\n")

    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "processed": processed,
                "abstained": abstained,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
