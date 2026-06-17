from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from annotation_modeling.extraction import (
    extract_structured_fields,
    normalize_date_of_last_lit,
    normalize_num_participants,
    normalize_num_studies,
)
from annotation_modeling.io_utils import ensure_serializable_label_list, load_jsonl, write_jsonl
from annotation_modeling.ontology import normalize_task_label, project_prediction_payload
from annotation_modeling.schema import CORE_TASKS


MULTILABEL_TASKS = {
    "revised_population",
    "revised_topic",
    "revised_outcome",
    "revised_study_type",
    "revised_review_type",
    "other_diseases",
}

EXTRACTION_TASKS = {"num_studies", "num_participants", "date_of_last_lit"}


@dataclass
class OGMRATaskArtifact:
    task_name: str
    task_type: str
    vectorizer: TfidfVectorizer
    estimator: Any
    label_encoder: Any = None
    multilabel_threshold: float | None = None


def _load_gold_rows(dataset_path: str | Path) -> list[dict]:
    rows = load_jsonl(dataset_path)
    filtered = []
    for row in rows:
        text = (row.get("input_text") or "").strip()
        if not text:
            continue
        normalized_labels = {}
        for task in CORE_TASKS:
            value = (row.get("labels") or {}).get(task.name)
            if task.name == "num_studies":
                normalized_labels[task.name] = normalize_num_studies(value)
            elif task.name == "num_participants":
                normalized_labels[task.name] = normalize_num_participants(value)
            elif task.name == "date_of_last_lit":
                normalized_labels[task.name] = normalize_date_of_last_lit(value)
            else:
                normalized_labels[task.name] = normalize_task_label(task.name, value)
        filtered.append({**row, "labels": normalized_labels})
    return filtered


def _load_weak_rows(weak_dataset_path: str | Path, excluded_dois: set[str] | None = None) -> list[dict]:
    rows = load_jsonl(weak_dataset_path)
    outputs = []
    excluded_dois = excluded_dois or set()
    for row in rows:
        text = (row.get("input_text") or "").strip()
        if not text or not row.get("has_weak_signal"):
            continue
        doi = str(row.get("doi") or "").strip().lower()
        if doi and doi in excluded_dois:
            continue
        weak_labels = {}
        for task in CORE_TASKS:
            if task.name in EXTRACTION_TASKS:
                weak_labels[task.name] = None
            else:
                weak_labels[task.name] = normalize_task_label(task.name, (row.get("weak_labels") or {}).get(task.name))
        outputs.append({**row, "labels": weak_labels})
    return outputs


def _prepare_training_examples(rows: list[dict], task_name: str, repeats: int = 1):
    prepared = []
    for row in rows:
        labels = (row.get("labels") or {}).get(task_name)
        if task_name in EXTRACTION_TASKS:
            if labels:
                prepared.extend([(row["input_text"], str(labels).strip())] * repeats)
            continue
        if task_name in MULTILABEL_TASKS:
            label_list = ensure_serializable_label_list(labels or [])
            if label_list:
                prepared.extend([(row["input_text"], label_list)] * repeats)
        else:
            if labels:
                prepared.extend([(row["input_text"], str(labels).strip())] * repeats)
    return prepared


def _fit_task_artifact(task_name: str, task_type: str, prepared_examples: list[tuple[str, Any]]):
    texts = [item[0] for item in prepared_examples]
    labels = [item[1] for item in prepared_examples]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000)
    x = vectorizer.fit_transform(texts)

    if task_name in MULTILABEL_TASKS:
        mlb = MultiLabelBinarizer()
        y = mlb.fit_transform(labels)
        if y.shape[1] == 0:
            return None
        estimator = OneVsRestClassifier(LogisticRegression(max_iter=3000, C=2.0))
        estimator.fit(x, y)
        return OGMRATaskArtifact(task_name=task_name, task_type=task_type, vectorizer=vectorizer, estimator=estimator, label_encoder=mlb)

    unique = sorted(set(labels))
    if len(unique) < 2:
        return None
    estimator = LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced")
    estimator.fit(x, labels)
    return OGMRATaskArtifact(task_name=task_name, task_type=task_type, vectorizer=vectorizer, estimator=estimator)


def _evaluate_extraction(validation_rows: list[dict], task_name: str) -> dict[str, Any]:
    gold_values = []
    pred_values = []
    for row in validation_rows:
        text = (row.get("input_text") or "").strip()
        gold_value = (row.get("labels") or {}).get(task_name)
        if not gold_value:
            continue
        predicted = extract_structured_fields(text).get(task_name)
        gold_values.append(str(gold_value))
        pred_values.append(str(predicted) if predicted is not None else None)
    if not gold_values:
        return {"status": "skipped", "reason": "insufficient_validation_examples", "examples": 0}
    exact = sum(1 for gold, pred in zip(gold_values, pred_values) if gold == pred)
    non_null = sum(1 for pred in pred_values if pred)
    return {
        "status": "rule_evaluated",
        "examples": len(gold_values),
        "exact_match": exact / len(gold_values),
        "non_null_prediction_rate": non_null / len(gold_values),
    }


def _predict_multilabel_with_threshold(artifact: OGMRATaskArtifact, texts: list[str], threshold: float):
    x = artifact.vectorizer.transform(texts)
    probabilities = artifact.estimator.predict_proba(x)
    predictions = []
    for row_probabilities in probabilities:
        labels = []
        for idx, probability in enumerate(row_probabilities):
            label = artifact.label_encoder.classes_[idx]
            if float(probability) >= threshold:
                labels.append(label)
        predictions.append(labels)
    return predictions


def _filter_multilabel_rows_to_known_classes(artifact: OGMRATaskArtifact, label_rows: list[list[str]]):
    known = set(artifact.label_encoder.classes_)
    filtered = []
    dropped = 0
    for row in label_rows:
        keep = [label for label in row if label in known]
        dropped += len(row) - len(keep)
        filtered.append(keep)
    return filtered, dropped


def _calibrate_multilabel_threshold(artifact: OGMRATaskArtifact, validation_rows: list[dict], task_name: str) -> float:
    prepared = _prepare_training_examples(validation_rows, task_name, repeats=1)
    if len(prepared) < 2:
        return 0.5
    texts = [item[0] for item in prepared]
    gold = [item[1] for item in prepared]
    filtered_gold, _ = _filter_multilabel_rows_to_known_classes(artifact, gold)
    y_true = artifact.label_encoder.transform(filtered_gold)
    best_threshold = 0.5
    best_score = -1.0
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        predicted_lists = _predict_multilabel_with_threshold(artifact, texts, threshold)
        y_pred = artifact.label_encoder.transform(predicted_lists)
        score = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        if score > best_score:
            best_score = score
            best_threshold = threshold
    return best_threshold


def _evaluate_artifact(artifact: OGMRATaskArtifact, validation_rows: list[dict], task_name: str) -> dict[str, Any]:
    prepared = _prepare_training_examples(validation_rows, task_name, repeats=1)
    if len(prepared) < 2:
        return {"status": "skipped", "reason": "insufficient_validation_examples", "examples": len(prepared)}

    texts = [item[0] for item in prepared]
    labels = [item[1] for item in prepared]
    x_val = artifact.vectorizer.transform(texts)

    if task_name in MULTILABEL_TASKS:
        threshold = _calibrate_multilabel_threshold(artifact, validation_rows, task_name)
        artifact.multilabel_threshold = threshold
        filtered_labels, dropped_validation_labels = _filter_multilabel_rows_to_known_classes(artifact, labels)
        y_true = artifact.label_encoder.transform(filtered_labels)
        predicted_lists = _predict_multilabel_with_threshold(artifact, texts, threshold)
        y_pred = artifact.label_encoder.transform(predicted_lists)
        return {
            "status": "trained",
            "examples": len(prepared),
            "label_count": int(y_true.shape[1]),
            "selected_threshold": threshold,
            "dropped_validation_labels": dropped_validation_labels,
            "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }

    y_pred = artifact.estimator.predict(x_val)
    return {
        "status": "trained",
        "examples": len(prepared),
        "label_count": len(set(labels)),
        "accuracy": float(accuracy_score(labels, y_pred)),
        "macro_f1": float(f1_score(labels, y_pred, average="macro", zero_division=0)),
    }


def train_ogmra_ws(
    gold_dataset_path: str | Path,
    weak_dataset_path: str | Path,
    output_model_path: str | Path,
    holdout_fraction: float = 0.25,
    seed: int = 42,
    gold_repeats: int = 5,
) -> dict[str, Any]:
    gold_rows = _load_gold_rows(gold_dataset_path)
    if len(gold_rows) < 8:
        raise ValueError("OGMRA-WS training requires at least 8 gold examples.")

    gold_train, gold_validation = train_test_split(gold_rows, test_size=holdout_fraction, random_state=seed)
    excluded_dois = {str(row.get("doi") or "").strip().lower() for row in gold_rows if row.get("doi")}
    weak_rows = _load_weak_rows(weak_dataset_path, excluded_dois=excluded_dois)

    artifacts: dict[str, OGMRATaskArtifact] = {}
    metrics: dict[str, dict[str, Any]] = {}

    for task in CORE_TASKS:
        if task.name in EXTRACTION_TASKS:
            metrics[task.name] = _evaluate_extraction(gold_validation, task.name)
            metrics[task.name]["gold_examples"] = sum(1 for row in gold_train if (row.get("labels") or {}).get(task.name))
            metrics[task.name]["weak_examples"] = 0
            continue

        gold_examples = _prepare_training_examples(gold_train, task.name, repeats=gold_repeats)
        weak_examples = _prepare_training_examples(weak_rows, task.name, repeats=1)
        combined = gold_examples + weak_examples

        if len(combined) < 4:
            metrics[task.name] = {
                "status": "skipped",
                "reason": "insufficient_training_examples",
                "gold_examples": len(gold_examples),
                "weak_examples": len(weak_examples),
            }
            continue

        artifact = _fit_task_artifact(task.name, task.task_type, combined)
        if artifact is None:
            metrics[task.name] = {
                "status": "skipped",
                "reason": "single_class_only_or_no_effective_labels",
                "gold_examples": len(gold_examples),
                "weak_examples": len(weak_examples),
            }
            continue

        artifacts[task.name] = artifact
        evaluation = _evaluate_artifact(artifact, gold_validation, task.name)
        evaluation["gold_examples"] = len(gold_examples)
        evaluation["weak_examples"] = len(weak_examples)
        metrics[task.name] = evaluation

    model_bundle = {
        "model_type": "ogmra_ws_sklearn",
        "gold_dataset_path": str(gold_dataset_path),
        "weak_dataset_path": str(weak_dataset_path),
        "gold_train_examples": len(gold_train),
        "gold_validation_examples": len(gold_validation),
        "tasks": artifacts,
        "metrics": metrics,
        "training_config": {
            "holdout_fraction": holdout_fraction,
            "seed": seed,
            "gold_repeats": gold_repeats,
        },
    }

    output = Path(output_model_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(model_bundle, handle)

    return {
        "status": "success",
        "model_path": str(output),
        "trained_tasks": sorted(list(artifacts.keys())),
        "gold_train_examples": len(gold_train),
        "gold_validation_examples": len(gold_validation),
        "weak_examples": len(weak_rows),
        "metrics": metrics,
    }


def load_model_bundle(model_path: str | Path) -> dict:
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict_rows(model_bundle: dict, candidate_rows: list[dict], abstain_below: float = 0.45) -> list[dict]:
    tasks: dict[str, OGMRATaskArtifact] = model_bundle["tasks"]
    outputs = []

    for row in candidate_rows:
        text = (row.get("input_text") or "").strip()
        normalized_payload: dict[str, Any] = {}
        labels: list[dict] = []
        confidences: list[float] = []

        if text:
            for task_name, artifact in tasks.items():
                x = artifact.vectorizer.transform([text])
                if task_name in MULTILABEL_TASKS:
                    threshold = artifact.multilabel_threshold or 0.5
                    probabilities = artifact.estimator.predict_proba(x)[0]
                    selected = []
                    for idx, probability in enumerate(probabilities):
                        label = artifact.label_encoder.classes_[idx]
                        if float(probability) >= threshold:
                            selected.append(label)
                            labels.append(
                                {
                                    "task_name": task_name,
                                    "label_value": label,
                                    "label_confidence": float(probability),
                                    "rank": len(selected),
                                    "is_positive": True,
                                }
                            )
                            confidences.append(float(probability))
                    if selected:
                        normalized_payload[task_name] = selected
                else:
                    label = artifact.estimator.predict(x)[0]
                    probabilities = artifact.estimator.predict_proba(x)[0]
                    classes = artifact.estimator.classes_
                    class_probability = 0.0
                    for idx, class_name in enumerate(classes):
                        if class_name == label:
                            class_probability = float(probabilities[idx])
                            break
                    normalized_payload[task_name] = label
                    labels.append(
                        {
                            "task_name": task_name,
                            "label_value": label,
                            "label_confidence": class_probability,
                            "rank": 1,
                            "is_positive": True,
                        }
                    )
                    confidences.append(class_probability)

            extracted = extract_structured_fields(text)
            for task_name, value in extracted.items():
                if not value:
                    continue
                normalized_payload[task_name] = value
                labels.append(
                    {
                        "task_name": task_name,
                        "label_value": value,
                        "label_confidence": 1.0,
                        "rank": 1,
                        "is_positive": True,
                    }
                )
                confidences.append(1.0)

        normalized_payload = project_prediction_payload(normalized_payload)
        overall_confidence = max(confidences) if confidences else 0.0
        should_abstain = overall_confidence < abstain_below or not labels

        outputs.append(
            {
                "primary_id": row["primary_id"],
                "doi": row.get("doi"),
                "title": row.get("title"),
                "abstract": row.get("abstract"),
                "journal": row.get("journal"),
                "year": row.get("year"),
                "source": row.get("source"),
                "prediction_status": "abstained" if should_abstain else "predicted",
                "overall_confidence": float(overall_confidence),
                "abstained": bool(should_abstain),
                "raw_payload": {
                    "predictor": "ogmra_ws_sklearn",
                    "trained_tasks": sorted(list(tasks.keys())),
                },
                "normalized_payload": None if should_abstain else normalized_payload,
                "labels": [] if should_abstain else labels,
            }
        )

    return outputs


def predict_dataset(model_path: str | Path, candidates_path: str | Path, output_path: str | Path, abstain_below: float = 0.45) -> dict[str, Any]:
    model_bundle = load_model_bundle(model_path)
    candidates = load_jsonl(candidates_path)
    outputs = predict_rows(model_bundle, candidates, abstain_below=abstain_below)
    abstained = sum(1 for row in outputs if row["abstained"])
    write_jsonl(output_path, outputs)
    return {
        "status": "success",
        "model_path": str(model_path),
        "candidates_path": str(candidates_path),
        "output_path": str(output_path),
        "processed": len(outputs),
        "abstained": abstained,
    }
