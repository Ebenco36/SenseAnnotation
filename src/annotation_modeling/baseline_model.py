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
class TaskArtifact:
    task_name: str
    task_type: str
    vectorizer: TfidfVectorizer
    estimator: Any
    label_encoder: Any = None


def _collect_training_rows(dataset_path: str | Path) -> list[dict]:
    rows = load_jsonl(dataset_path)
    filtered = []
    for row in rows:
        if not (row.get("input_text") or "").strip():
            continue
        labels = dict(row.get("labels") or {})
        labels["num_studies"] = normalize_num_studies(labels.get("num_studies"))
        labels["num_participants"] = normalize_num_participants(labels.get("num_participants"))
        labels["date_of_last_lit"] = normalize_date_of_last_lit(labels.get("date_of_last_lit"))
        filtered.append({**row, "labels": labels})
    return filtered


def _prepare_task_targets(rows: list[dict], task_name: str):
    prepared = []
    for row in rows:
        labels = (row.get("labels") or {}).get(task_name)
        if task_name in EXTRACTION_TASKS:
            if labels:
                prepared.append((row["input_text"], str(labels).strip()))
            continue
        if task_name in MULTILABEL_TASKS:
            label_list = ensure_serializable_label_list(labels or [])
            if label_list:
                prepared.append((row["input_text"], label_list))
        else:
            if labels:
                prepared.append((row["input_text"], str(labels).strip()))
    return prepared


def train_baseline(dataset_path: str | Path, output_model_path: str | Path, holdout_fraction: float = 0.2, seed: int = 42) -> dict:
    rows = _collect_training_rows(dataset_path)
    artifacts: dict[str, TaskArtifact] = {}
    metrics: dict[str, dict[str, Any]] = {}

    for task in CORE_TASKS:
        if task.name in EXTRACTION_TASKS:
            prepared = _prepare_task_targets(rows, task.name)
            if len(prepared) < 2:
                metrics[task.name] = {"status": "skipped", "reason": "insufficient_labeled_examples", "examples": len(prepared)}
                continue
            gold_values = [item[1] for item in prepared]
            pred_values = [extract_structured_fields(item[0]).get(task.name) for item in prepared]
            exact = sum(1 for gold, pred in zip(gold_values, pred_values) if gold == pred)
            non_null = sum(1 for pred in pred_values if pred)
            metrics[task.name] = {
                "status": "rule_evaluated",
                "examples": len(prepared),
                "exact_match": exact / len(prepared),
                "non_null_prediction_rate": non_null / len(prepared),
            }
            continue

        prepared = _prepare_task_targets(rows, task.name)
        if len(prepared) < 4:
            metrics[task.name] = {"status": "skipped", "reason": "insufficient_labeled_examples", "examples": len(prepared)}
            continue

        texts = [item[0] for item in prepared]
        labels = [item[1] for item in prepared]

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
        x = vectorizer.fit_transform(texts)

        if task.name in MULTILABEL_TASKS:
            mlb = MultiLabelBinarizer()
            y = mlb.fit_transform(labels)
            if y.shape[1] == 0:
                metrics[task.name] = {"status": "skipped", "reason": "no_effective_labels", "examples": len(prepared)}
                continue
            estimator = OneVsRestClassifier(LogisticRegression(max_iter=2000))
            artifact = TaskArtifact(task_name=task.name, task_type=task.task_type, vectorizer=vectorizer, estimator=estimator, label_encoder=mlb)
        else:
            unique = sorted(set(labels))
            if len(unique) < 2:
                metrics[task.name] = {"status": "skipped", "reason": "single_class_only", "examples": len(prepared), "labels": unique}
                continue
            y = labels
            estimator = LogisticRegression(max_iter=2000)
            artifact = TaskArtifact(task_name=task.name, task_type=task.task_type, vectorizer=vectorizer, estimator=estimator)

        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=holdout_fraction, random_state=seed)
        artifact.estimator.fit(x_train, y_train)

        if task.name in MULTILABEL_TASKS:
            y_pred = artifact.estimator.predict(x_test)
            metrics[task.name] = {
                "status": "trained",
                "examples": len(prepared),
                "label_count": int(y.shape[1]),
                "micro_f1": float(f1_score(y_test, y_pred, average="micro", zero_division=0)),
                "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            }
        else:
            y_pred = artifact.estimator.predict(x_test)
            metrics[task.name] = {
                "status": "trained",
                "examples": len(prepared),
                "label_count": len(set(labels)),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            }

        artifacts[task.name] = artifact

    model_bundle = {
        "model_type": "sklearn_multitask_baseline",
        "dataset_path": str(dataset_path),
        "tasks": artifacts,
        "metrics": metrics,
    }

    output = Path(output_model_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(model_bundle, handle)

    return {
        "status": "success",
        "dataset_path": str(dataset_path),
        "model_path": str(output),
        "trained_tasks": sorted(list(artifacts.keys())),
        "metrics": metrics,
    }


def load_model_bundle(model_path: str | Path) -> dict:
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def _predict_multilabel(artifact: TaskArtifact, text: str, threshold: float) -> tuple[list[str], list[dict]]:
    x = artifact.vectorizer.transform([text])
    probabilities = artifact.estimator.predict_proba(x)[0]
    selected = []
    label_rows = []
    for idx, probability in enumerate(probabilities):
        label = artifact.label_encoder.classes_[idx]
        if float(probability) >= threshold:
            selected.append(label)
            label_rows.append(
                {
                    "task_name": artifact.task_name,
                    "label_value": label,
                    "label_confidence": float(probability),
                    "rank": len(selected),
                    "is_positive": True,
                }
            )
    return selected, label_rows


def _predict_single_label(artifact: TaskArtifact, text: str) -> tuple[str | None, list[dict]]:
    x = artifact.vectorizer.transform([text])
    label = artifact.estimator.predict(x)[0]
    probabilities = artifact.estimator.predict_proba(x)[0]
    classes = artifact.estimator.classes_
    class_probability = 0.0
    for idx, class_name in enumerate(classes):
        if class_name == label:
            class_probability = float(probabilities[idx])
            break
    return label, [
        {
            "task_name": artifact.task_name,
            "label_value": label,
            "label_confidence": class_probability,
            "rank": 1,
            "is_positive": True,
        }
    ]


def predict_dataset(model_path: str | Path, candidates_path: str | Path, output_path: str | Path, threshold: float = 0.5, abstain_below: float = 0.4) -> dict:
    model_bundle = load_model_bundle(model_path)
    tasks: dict[str, TaskArtifact] = model_bundle["tasks"]
    candidates = load_jsonl(candidates_path)
    outputs = []
    abstained = 0

    for row in candidates:
        text = (row.get("input_text") or "").strip()
        normalized_payload: dict[str, Any] = {}
        labels: list[dict] = []
        confidences: list[float] = []

        for task_name, artifact in tasks.items():
            if not text:
                continue
            if task_name in MULTILABEL_TASKS:
                selected, label_rows = _predict_multilabel(artifact, text, threshold=threshold)
                if selected:
                    normalized_payload[task_name] = selected
                    labels.extend(label_rows)
                    confidences.extend([float(item["label_confidence"]) for item in label_rows])
            else:
                label, label_rows = _predict_single_label(artifact, text)
                if label:
                    normalized_payload[task_name] = label
                    labels.extend(label_rows)
                    confidences.extend([float(item["label_confidence"]) for item in label_rows])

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

        overall_confidence = max(confidences) if confidences else 0.0
        should_abstain = overall_confidence < abstain_below or not labels
        if should_abstain:
            abstained += 1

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
                    "predictor": "sklearn_multitask_baseline",
                    "trained_tasks": sorted(list(tasks.keys())),
                },
                "normalized_payload": None if should_abstain else normalized_payload,
                "labels": [] if should_abstain else labels,
            }
        )

    write_jsonl(output_path, outputs)
    return {
        "status": "success",
        "model_path": str(model_path),
        "candidates_path": str(candidates_path),
        "output_path": str(output_path),
        "processed": len(outputs),
        "abstained": abstained,
    }
