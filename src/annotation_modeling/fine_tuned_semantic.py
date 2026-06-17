from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

import transformers.utils.logging as _hf_logging
_hf_logging.set_verbosity_info()  # make Trainer emit step-level progress to stderr

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from annotation_modeling.io_utils import ensure_serializable_label_list, load_jsonl, write_jsonl
from annotation_modeling.ontology import normalize_task_label, project_prediction_payload
from annotation_modeling.schema import AUXILIARY_TASK_NAMES, PRIMARY_SEMANTIC_TASK_NAMES

SEMANTIC_TASK_NAMES = PRIMARY_SEMANTIC_TASK_NAMES | AUXILIARY_TASK_NAMES
_TRAINABLE_TASK_NAMES = SEMANTIC_TASK_NAMES
MULTILABEL_TASKS = {
    "revised_population",
    "revised_topic",
    "revised_outcome",
    "revised_study_type",
    "revised_review_type",
    "other_diseases",
}

# ── Longformer helpers ────────────────────────────────────────────────────────

def _is_longformer(backbone: str) -> bool:
    """Return True when the backbone is a Longformer-family model."""
    return "longformer" in backbone.lower()


def _add_global_attention_batch(encodings: dict) -> dict:
    """Inject global_attention_mask into a batch encoding (list-of-lists).

    Only the [CLS] token (index 0) receives global attention; all others get 0.
    This is the standard Longformer usage pattern for classification tasks.
    """
    encodings["global_attention_mask"] = [
        [1] + [0] * (len(ids) - 1) for ids in encodings["input_ids"]
    ]
    return encodings


def _add_global_attention_single(encoded: dict) -> dict:
    """Inject global_attention_mask into a single-example pt BatchEncoding."""
    seq_len = encoded["input_ids"].shape[1]
    global_attn = torch.zeros((1, seq_len), dtype=torch.long)
    global_attn[0, 0] = 1  # [CLS] gets global attention
    encoded["global_attention_mask"] = global_attn
    return encoded


def _encode_with_window(
    tokenizer, text: str, max_length: int, *, random_window: bool = False, title_reserved: int = 64
) -> dict[str, list[int]]:
    """Tokenize text with optional random window sampling for training augmentation.

    When random_window=True and the text exceeds max_length, always keeps the
    first title_reserved tokens (title + opening), then randomly samples the
    remaining budget from anywhere in the body.  This teaches the model to
    recognise signals at any position — not just the opening 512 tokens.

    When random_window=False (inference / validation), deterministically takes
    the first max_length tokens.
    """
    body_budget = max_length - 2  # reserve for [CLS] and [SEP]
    all_ids = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]

    if len(all_ids) <= body_budget:
        window_ids = all_ids
    elif random_window:
        title_ids = all_ids[:title_reserved]
        rest = all_ids[title_reserved:]
        remaining_budget = body_budget - len(title_ids)
        if len(rest) <= remaining_budget:
            window_ids = title_ids + rest
        else:
            start = random.randint(0, len(rest) - remaining_budget)
            window_ids = title_ids + rest[start : start + remaining_budget]
    else:
        window_ids = all_ids[:body_budget]

    input_ids = [tokenizer.cls_token_id] + window_ids + [tokenizer.sep_token_id]
    attention_mask = [1] * len(input_ids)
    pad_len = max_length - len(input_ids)
    if pad_len > 0:
        input_ids += [tokenizer.pad_token_id] * pad_len
        attention_mask += [0] * pad_len
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _sliding_window_logits(
    model, tokenizer, text: str, max_length: int, stride: int = 128
) -> list[float]:
    """Run the model over all overlapping windows, max-pool logits across windows.

    Max-pooling (vs mean) preserves the highest signal for each class — a label
    that appears once in the Results section still fires even if absent elsewhere.
    Stride of 128 means consecutive windows share 75% of their tokens, providing
    smooth coverage without duplicating computation excessively.
    """
    body_budget = max_length - 2
    all_ids = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]

    if len(all_ids) <= body_budget:
        encoded = _encode_with_window(tokenizer, text, max_length)
        inputs = {k: torch.tensor([v]) for k, v in encoded.items()}
        with torch.no_grad():
            return model(**inputs).logits.detach().cpu().tolist()[0]

    step = max_length - stride
    all_window_logits: list[list[float]] = []
    pos = 0
    while pos < len(all_ids):
        end = min(pos + body_budget, len(all_ids))
        chunk = all_ids[pos:end]
        input_ids = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
        attention_mask = [1] * len(input_ids)
        pad_len = max_length - len(input_ids)
        if pad_len > 0:
            input_ids += [tokenizer.pad_token_id] * pad_len
            attention_mask += [0] * pad_len
        inputs = {
            "input_ids": torch.tensor([input_ids]),
            "attention_mask": torch.tensor([attention_mask]),
        }
        with torch.no_grad():
            logits = model(**inputs).logits.detach().cpu().tolist()[0]
        all_window_logits.append(logits)
        if end == len(all_ids):
            break
        pos += step

    if not all_window_logits:
        return []
    return [max(w[i] for w in all_window_logits) for i in range(len(all_window_logits[0]))]


@dataclass
class TextDataset(torch.utils.data.Dataset):
    """On-the-fly tokenising dataset with optional random window augmentation.

    Unlike EncodedDataset (which pre-tokenises once), this tokenises in
    __getitem__ so a different random window is sampled on every access —
    meaning each training epoch sees a different slice of the full text.
    """
    texts:         list[str]
    labels:        list[Any]
    tokenizer:     Any
    max_length:    int
    random_window: bool = False

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoded = _encode_with_window(
            self.tokenizer, self.texts[idx], self.max_length, random_window=self.random_window
        )
        item = {
            "input_ids":      torch.tensor(encoded["input_ids"]),
            "attention_mask": torch.tensor(encoded["attention_mask"]),
        }
        label_value = self.labels[idx]
        if isinstance(label_value, list):
            item["labels"] = torch.tensor(label_value, dtype=torch.float)
        else:
            item["labels"] = torch.tensor(label_value, dtype=torch.long)
        return item


def _resolve_lora_target_modules(model) -> list[str]:
    module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    # Longformer has both local (query/key/value) and global (query_global/…) projections
    longformer_global = [n for n in ("query_global", "key_global", "value_global") if n in module_names]
    if longformer_global:
        # Target both local and global attention heads
        local = [n for n in ("query", "key", "value") if n in module_names]
        return local + longformer_global
    # BERT / RoBERTa / PubMedBERT
    bert_like = [n for n in ("query", "key", "value") if n in module_names]
    if bert_like:
        return bert_like
    # DistilBERT
    distilbert_like = [n for n in ("q_lin", "k_lin", "v_lin") if n in module_names]
    if distilbert_like:
        return distilbert_like
    raise ValueError("Unable to resolve LoRA target modules for the selected backbone.")


def _load_gold_rows(dataset_path: str | Path) -> list[dict]:
    rows = load_jsonl(dataset_path)
    filtered = []
    for row in rows:
        text = (row.get("input_text") or "").strip()
        if not text:
            continue
        normalized_labels = {}
        for task_name in _TRAINABLE_TASK_NAMES:
            normalized_labels[task_name] = normalize_task_label(task_name, (row.get("labels") or {}).get(task_name))
        filtered.append({**row, "labels": normalized_labels})
    return filtered


def _load_weak_rows(weak_dataset_path: str | Path | None, excluded_dois: set[str] | None = None) -> list[dict]:
    if not weak_dataset_path:
        return []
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
        for task_name in _TRAINABLE_TASK_NAMES:
            weak_labels[task_name] = normalize_task_label(task_name, (row.get("weak_labels") or {}).get(task_name))
        task_confidences = {task_name: float((row.get("weak_task_confidences") or {}).get(task_name) or 0.0) for task_name in _TRAINABLE_TASK_NAMES}
        outputs.append({**row, "labels": weak_labels, "task_confidences": task_confidences})
    return outputs


def _prepare_training_examples(
    rows: list[dict],
    task_name: str,
    repeats: int = 1,
    *,
    min_task_confidence: float | None = None,
    require_confidence: bool = False,
) -> list[tuple[str, Any]]:
    prepared = []
    for row in rows:
        task_confidence = float((row.get("task_confidences") or {}).get(task_name) or 0.0)
        if min_task_confidence is not None:
            if require_confidence and task_name not in (row.get("task_confidences") or {}):
                continue
            if task_confidence < min_task_confidence:
                continue
        label_value = (row.get("labels") or {}).get(task_name)
        if task_name in MULTILABEL_TASKS:
            labels = ensure_serializable_label_list(label_value or [])
            if labels:
                prepared.extend([(row["input_text"], labels)] * repeats)
        else:
            if label_value:
                prepared.extend([(row["input_text"], str(label_value).strip())] * repeats)
    return prepared


def _downsample_weak_examples(
    weak_examples: list[tuple[str, Any]],
    *,
    gold_example_count: int,
    seed: int,
    max_weak_to_gold_ratio: float | None = None,
    max_weak_examples: int | None = None,
) -> list[tuple[str, Any]]:
    if not weak_examples:
        return weak_examples

    allowed = len(weak_examples)
    if max_weak_to_gold_ratio is not None and gold_example_count > 0:
        ratio_cap = max(1, int(math.ceil(gold_example_count * max_weak_to_gold_ratio)))
        allowed = min(allowed, ratio_cap)
    if max_weak_examples is not None:
        allowed = min(allowed, max_weak_examples)
    if allowed >= len(weak_examples):
        return weak_examples

    rng = random.Random(seed)
    sampled = list(weak_examples)
    rng.shuffle(sampled)
    return sampled[:allowed]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _softmax(logits: list[float]) -> list[float]:
    max_logit = max(logits)
    exps = [math.exp(value - max_logit) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def _filter_multilabel_rows(classes: list[str], label_rows: list[list[str]]) -> tuple[list[list[str]], int]:
    known = set(classes)
    filtered = []
    dropped = 0
    for row in label_rows:
        keep = [label for label in row if label in known]
        dropped += len(row) - len(keep)
        filtered.append(keep)
    return filtered, dropped


def _select_threshold(logits_rows: list[list[float]], classes: list[str], gold_rows: list[list[str]]) -> float:
    if not logits_rows or not classes:
        return 0.5
    filtered_gold, _ = _filter_multilabel_rows(classes, gold_rows)
    best_threshold = 0.5
    best_score = -1.0
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        y_true = []
        y_pred = []
        for logits, gold in zip(logits_rows, filtered_gold):
            probs = [_sigmoid(value) for value in logits]
            pred = [1 if prob >= threshold else 0 for prob in probs]
            truth = [1 if label in gold else 0 for label in classes]
            y_true.append(truth)
            y_pred.append(pred)
        score = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        if score > best_score:
            best_score = score
            best_threshold = threshold
    return best_threshold


def _predict_logits(
    model, tokenizer, texts: list[str], max_length: int, *, is_longformer: bool = False
) -> list[list[float]]:
    model.eval()
    if is_longformer:
        # Longformer already handles long sequences via its built-in sliding window attention
        outputs = []
        for text in texts:
            encoded = tokenizer(text, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            encoded = _add_global_attention_single(encoded)
            with torch.no_grad():
                logits = model(**encoded).logits.detach().cpu().tolist()[0]
            outputs.append(logits)
        return outputs
    return [_sliding_window_logits(model, tokenizer, text, max_length) for text in texts]


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def train_finetuned_semantic(
    gold_dataset_path: str | Path,
    output_model_dir: str | Path,
    backbone: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    weak_dataset_path: str | Path | None = None,
    holdout_fraction: float = 0.25,
    seed: int = 42,
    gold_repeats: int = 3,
    epochs: int = 2,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 2e-5,
    max_length: int = 384,
    max_steps: int | None = None,
    local_files_only: bool = True,
    tasks: list[str] | None = None,
    use_peft: bool = True,
    max_weak_to_gold_ratio: float | None = None,
    max_weak_examples_per_task: int | None = None,
    min_weak_task_confidence: float | None = None,
) -> dict[str, Any]:
    gold_rows = _load_gold_rows(gold_dataset_path)
    if len(gold_rows) < 8:
        raise ValueError("Fine-tuned semantic training requires at least 8 gold examples.")

    gold_train, gold_validation = train_test_split(gold_rows, test_size=holdout_fraction, random_state=seed)
    excluded_dois = {str(row.get("doi") or "").strip().lower() for row in gold_rows if row.get("doi")}
    weak_rows = _load_weak_rows(weak_dataset_path, excluded_dois=excluded_dois)

    selected_tasks = list(tasks or sorted(_TRAINABLE_TASK_NAMES))
    output_root = Path(output_model_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=local_files_only)

    task_manifests = {}
    metrics = {}

    for task_name in selected_tasks:
        gold_examples = _prepare_training_examples(gold_train, task_name, repeats=gold_repeats)
        weak_examples = _prepare_training_examples(
            weak_rows,
            task_name,
            repeats=1,
            min_task_confidence=min_weak_task_confidence,
            require_confidence=min_weak_task_confidence is not None,
        )
        weak_examples = _downsample_weak_examples(
            weak_examples,
            gold_example_count=len(gold_examples),
            seed=seed + sum(ord(ch) for ch in task_name),
            max_weak_to_gold_ratio=max_weak_to_gold_ratio,
            max_weak_examples=max_weak_examples_per_task,
        )
        combined = gold_examples + weak_examples
        if len(combined) < 4:
            metrics[task_name] = {
                "status": "skipped",
                "reason": "insufficient_training_examples",
                "gold_examples": len(gold_examples),
                "weak_examples": len(weak_examples),
            }
            continue

        train_texts = [text for text, _ in combined]
        train_labels_raw = [labels for _, labels in combined]
        validation_examples = _prepare_training_examples(gold_validation, task_name, repeats=1)
        if len(validation_examples) < 2:
            metrics[task_name] = {
                "status": "skipped",
                "reason": "insufficient_validation_examples",
                "gold_examples": len(gold_examples),
                "weak_examples": len(weak_examples),
            }
            continue

        task_dir = output_root / "tasks" / task_name
        use_longformer = _is_longformer(backbone)
        validation_texts = [text for text, _ in validation_examples]

        if task_name in MULTILABEL_TASKS:
            classes = sorted({label for labels in train_labels_raw for label in labels})
            if not classes:
                metrics[task_name] = {
                    "status": "skipped",
                    "reason": "no_effective_labels",
                    "gold_examples": len(gold_examples),
                    "weak_examples": len(weak_examples),
                }
                continue
            class_index = {label: idx for idx, label in enumerate(classes)}
            train_targets = [[1.0 if label in labels else 0.0 for label in classes] for labels in train_labels_raw]
            validation_gold = [labels for _, labels in validation_examples]
            config = AutoConfig.from_pretrained(
                backbone,
                local_files_only=local_files_only,
                num_labels=len(classes),
                problem_type="multi_label_classification",
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                backbone,
                config=config,
                local_files_only=local_files_only,
            )
            if use_peft:
                from peft import LoraConfig, TaskType, get_peft_model  # noqa: PLC0415
                peft_config = LoraConfig(
                    task_type=TaskType.SEQ_CLS,
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0.1,
                    target_modules=_resolve_lora_target_modules(model),
                )
                model = get_peft_model(model, peft_config)
            # random_window=True: each epoch samples a different 512-token window,
            # ensuring the model learns signals from all positions in the full text
            train_dataset = TextDataset(train_texts, train_targets, tokenizer, max_length, random_window=not use_longformer)
        else:
            classes = sorted({label for label in train_labels_raw})
            if len(classes) < 2:
                metrics[task_name] = {
                    "status": "skipped",
                    "reason": "single_class_only",
                    "gold_examples": len(gold_examples),
                    "weak_examples": len(weak_examples),
                    "labels": classes,
                }
                continue
            class_index = {label: idx for idx, label in enumerate(classes)}
            train_targets = [class_index[label] for label in train_labels_raw]
            validation_gold = [label for _, label in validation_examples]
            config = AutoConfig.from_pretrained(
                backbone,
                local_files_only=local_files_only,
                num_labels=len(classes),
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                backbone,
                config=config,
                local_files_only=local_files_only,
            )
            if use_peft:
                from peft import LoraConfig, TaskType, get_peft_model  # noqa: PLC0415
                peft_config = LoraConfig(
                    task_type=TaskType.SEQ_CLS,
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0.1,
                    target_modules=_resolve_lora_target_modules(model),
                )
                model = get_peft_model(model, peft_config)
            train_dataset = TextDataset(train_texts, train_targets, tokenizer, max_length, random_window=not use_longformer)

        training_args = TrainingArguments(
            output_dir=str(task_dir / "trainer"),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            num_train_epochs=epochs,
            learning_rate=learning_rate,
            seed=seed,
            logging_strategy="steps",
            logging_steps=max(1, gradient_accumulation_steps),
            save_strategy="no",
            eval_strategy="no",
            report_to=[],
            disable_tqdm=True,
            max_steps=max_steps if max_steps is not None else -1,
            remove_unused_columns=False,
        )
        trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
        trainer.train()

        model_save_dir = task_dir / "model"
        model.save_pretrained(model_save_dir)
        tokenizer.save_pretrained(model_save_dir)

        validation_logits = _predict_logits(model, tokenizer, validation_texts, max_length=max_length, is_longformer=use_longformer)
        if task_name in MULTILABEL_TASKS:
            threshold = _select_threshold(validation_logits, classes, validation_gold)
            filtered_gold, dropped_labels = _filter_multilabel_rows(classes, validation_gold)
            y_true = [[1 if label in labels else 0 for label in classes] for labels in filtered_gold]
            y_pred = []
            for logits in validation_logits:
                probs = [_sigmoid(value) for value in logits]
                y_pred.append([1 if prob >= threshold else 0 for prob in probs])
            metrics[task_name] = {
                "status": "trained",
                "examples": len(validation_examples),
                "label_count": len(classes),
                "selected_threshold": threshold,
                "dropped_validation_labels": dropped_labels,
                "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "gold_examples": len(gold_examples),
                "weak_examples": len(weak_examples),
            }
        else:
            y_pred = [classes[max(range(len(logits)), key=lambda idx: logits[idx])] for logits in validation_logits]
            metrics[task_name] = {
                "status": "trained",
                "examples": len(validation_examples),
                "label_count": len(classes),
                "accuracy": float(accuracy_score(validation_gold, y_pred)),
                "macro_f1": float(f1_score(validation_gold, y_pred, average="macro", zero_division=0)),
                "gold_examples": len(gold_examples),
                "weak_examples": len(weak_examples),
            }

        task_manifests[task_name] = {
            "task_name": task_name,
            "task_type": "multi_label" if task_name in MULTILABEL_TASKS else "single_label",
            "classes": classes,
            "threshold": metrics[task_name].get("selected_threshold", 0.5),
            "model_dir": str(model_save_dir.resolve()),
            "backbone": backbone,
            "peft_enabled": use_peft,
            "max_length": max_length,
        }

    manifest = {
        "model_type": "fine_tuned_semantic_v1",
        "backbone": backbone,
        "local_files_only": local_files_only,
        "gold_dataset_path": str(gold_dataset_path),
        "weak_dataset_path": str(weak_dataset_path) if weak_dataset_path else None,
        "gold_train_examples": len(gold_train),
        "gold_validation_examples": len(gold_validation),
        "tasks": task_manifests,
        "metrics": metrics,
        "training_config": {
            "holdout_fraction": holdout_fraction,
            "seed": seed,
            "gold_repeats": gold_repeats,
            "epochs": epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "effective_batch_size": batch_size * gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "max_steps": max_steps,
            "use_peft": use_peft,
            "max_weak_to_gold_ratio": max_weak_to_gold_ratio,
            "max_weak_examples_per_task": max_weak_examples_per_task,
            "min_weak_task_confidence": min_weak_task_confidence,
        },
    }
    _save_json(output_root / "manifest.json", manifest)
    return {
        "status": "success",
        "model_dir": str(output_root),
        "model_type": manifest["model_type"],
        "trained_tasks": sorted(list(task_manifests.keys())),
        "metrics": metrics,
        "gold_train_examples": len(gold_train),
        "gold_validation_examples": len(gold_validation),
        "weak_examples": len(weak_rows),
    }


def load_model_bundle(model_dir: str | Path) -> dict[str, Any]:
    model_root = Path(model_dir)
    manifest = json.loads((model_root / "manifest.json").read_text(encoding="utf-8"))
    task_runtimes = {}
    for task_name, task_meta in manifest["tasks"].items():
        model_path = task_meta["model_dir"]
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if task_meta.get("peft_enabled"):
            config = AutoConfig.from_pretrained(
                task_meta["backbone"],
                local_files_only=True,
                num_labels=len(task_meta["classes"]),
                problem_type="multi_label_classification" if task_meta["task_type"] == "multi_label" else None,
            )
            base_model = AutoModelForSequenceClassification.from_pretrained(
                task_meta["backbone"],
                config=config,
                local_files_only=True,
            )
            from peft import PeftModel  # noqa: PLC0415
            model = PeftModel.from_pretrained(base_model, model_path, is_trainable=False)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        task_runtimes[task_name] = {
            "meta": task_meta,
            "tokenizer": tokenizer,
            "model": model,
        }
    manifest["task_runtimes"] = task_runtimes
    return manifest


def predict_rows(model_bundle: dict[str, Any], candidate_rows: list[dict], threshold_default: float = 0.5) -> list[dict]:
    outputs = []
    task_runtimes = model_bundle["task_runtimes"]
    for row in candidate_rows:
        text = (row.get("input_text") or "").strip()
        normalized_payload: dict[str, Any] = {}
        labels: list[dict] = []
        confidences: list[float] = []
        if text:
            for task_name, runtime in task_runtimes.items():
                meta = runtime["meta"]
                tokenizer = runtime["tokenizer"]
                model = runtime["model"]
                model.eval()
                if _is_longformer(meta.get("backbone", "")):
                    encoded = tokenizer(text, truncation=True, padding=True, max_length=meta["max_length"], return_tensors="pt")
                    encoded = _add_global_attention_single(encoded)
                    with torch.no_grad():
                        logits = model(**encoded).logits.detach().cpu().tolist()[0]
                else:
                    logits = _sliding_window_logits(model, tokenizer, text, meta["max_length"])
                classes = meta["classes"]
                if meta["task_type"] == "multi_label":
                    threshold = float(meta.get("threshold", threshold_default))
                    selected = []
                    for idx, value in enumerate(logits):
                        probability = _sigmoid(float(value))
                        if probability >= threshold:
                            label = classes[idx]
                            selected.append(label)
                            labels.append(
                                {
                                    "task_name": task_name,
                                    "label_value": label,
                                    "label_confidence": probability,
                                    "rank": len(selected),
                                    "is_positive": True,
                                }
                            )
                            confidences.append(probability)
                    if selected:
                        normalized_payload[task_name] = selected
                else:
                    probabilities = _softmax([float(value) for value in logits])
                    best_index = max(range(len(probabilities)), key=lambda idx: probabilities[idx])
                    best_label = classes[best_index]
                    best_probability = float(probabilities[best_index])
                    normalized_payload[task_name] = best_label
                    labels.append(
                        {
                            "task_name": task_name,
                            "label_value": best_label,
                            "label_confidence": best_probability,
                            "rank": 1,
                            "is_positive": True,
                        }
                    )
                    confidences.append(best_probability)

        normalized_payload = project_prediction_payload(normalized_payload)
        overall_confidence = max(confidences) if confidences else 0.0
        outputs.append(
            {
                "primary_id": row["primary_id"],
                "doi": row.get("doi"),
                "title": row.get("title"),
                "abstract": row.get("abstract"),
                "journal": row.get("journal"),
                "year": row.get("year"),
                "source": row.get("source"),
                "prediction_status": "predicted" if labels else "abstained",
                "overall_confidence": float(overall_confidence),
                "abstained": not bool(labels),
                "raw_payload": {
                    "predictor": "fine_tuned_semantic_v1",
                    "backbone": model_bundle["backbone"],
                    "trained_tasks": sorted(list(task_runtimes.keys())),
                },
                "normalized_payload": None if not labels else normalized_payload,
                "labels": [] if not labels else labels,
            }
        )
    return outputs


def predict_dataset(model_dir: str | Path, candidates_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    bundle = load_model_bundle(model_dir)
    candidates = load_jsonl(candidates_path)
    outputs = predict_rows(bundle, candidates)
    write_jsonl(output_path, outputs)
    abstained = sum(1 for row in outputs if row["abstained"])
    return {
        "status": "success",
        "model_dir": str(model_dir),
        "candidates_path": str(candidates_path),
        "output_path": str(output_path),
        "processed": len(outputs),
        "abstained": abstained,
    }
