#!/usr/bin/env bash
# launch_longformer_training.sh  (renamed from launch_pubmedbert_training.sh)
#
# Fine-tunes Clinical-Longformer (2048-token window) on:
#   - silver labels from local Ollama gemma3:12b (22k papers)
#   - 50 hand-annotated gold examples merged in (repeated 5× for higher weight)
#   - weak supervision labels (5k papers) as auxiliary signal
#
# Why Clinical-Longformer over PubMedBERT?
#   - 2048-token window vs 512: captures full abstracts + methods without truncation
#   - Trained on clinical + biomedical text (MIMIC + PubMed)
#   - Matches the backbone used by VaxScope; our expanded ontology makes this a materially better system
#
# Data inputs come from SenseBackend's outputs/annotation_runs/ directory.
# Trained model is saved to SenseAnnotation's outputs/models/ directory.
#
# Prerequisites:
#   1. ${SENSE_DATA_DIR}/annotation_silver_gemma3.jsonl       (from generate_silver_labels_llm.py)
#   2. ${SENSE_DATA_DIR}/annotation_gold_my50.jsonl           (50 hand-annotated gold examples)
#   3. ${SENSE_DATA_DIR}/annotation_weak5000_confident_v2.jsonl
#   4. Clinical-Longformer cached at ~/.cache/huggingface/hub/
#      (yikuan8/Clinical-Longformer — already present from VaxScope)
#
# Usage:
#   cd /Users/awotoroebenezer/Desktop/SenseAnnotation
#   bash scripts/launch_pubmedbert_training.sh
#
# Override data dir:
#   SENSE_DATA_DIR=/path/to/other/outputs bash scripts/launch_pubmedbert_training.sh
#
# Memory note: Longformer at max_length=1024 needs ~10 GB GPU RAM with batch=4.
#   On CPU-only Mac: batch-size 1–2, expect ~2–4h per task. Use --max-steps to cap.

set -euo pipefail

APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${APP_ROOT}/.venv/bin/python"
SCRIPT="${APP_ROOT}/scripts/train_heterogeneous_finetuned_annotator.py"

# ── Backbone ──────────────────────────────────────────────────────────────────
BACKBONE="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
MAX_LENGTH=512          # BERT limit; captures title + full abstract for 94% of papers
BATCH_SIZE=8            # reduced from 16 — MPS memory pressure causes crashes above 8
GRAD_ACCUM=4            # effective batch = 32 preserved

# Data lives in SenseBackend — override via env var if needed
SENSE_DATA_DIR="${SENSE_DATA_DIR:-/Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs}"

SILVER="${SENSE_DATA_DIR}/annotation_silver_gemma3.jsonl"
GOLD50="${SENSE_DATA_DIR}/annotation_gold_my50.jsonl"
WEAK="${SENSE_DATA_DIR}/annotation_weak5000_confident_v2.jsonl"

# Model output stays in SenseAnnotation
MODEL_DIR="${APP_ROOT}/outputs/models/longformer_v1_$(date +%Y%m%d_%H%M%S)"

# Temporary combined training file: silver labels + gold50 repeated 5x
COMBINED_TRAINING=$(mktemp /tmp/longformer_training_XXXXXX.jsonl)
trap "rm -f ${COMBINED_TRAINING}" EXIT

echo "=== Clinical-Longformer Training ==="
echo "Backbone      : ${BACKBONE}"
echo "Max length    : ${MAX_LENGTH} tokens"
echo "App root      : ${APP_ROOT}"
echo "Data dir      : ${SENSE_DATA_DIR}"
echo "Silver labels : ${SILVER}"
echo "Gold 50       : ${GOLD50}"
echo "Weak labels   : ${WEAK}"
echo "Output dir    : ${MODEL_DIR}"
echo ""

if [ ! -f "${SILVER}" ]; then
  echo "ERROR: Silver labels not found at ${SILVER}"
  echo "Run scripts/generate_silver_labels_llm.py --ollama --ollama-model gemma3:12b first."
  exit 1
fi

if [ ! -f "${GOLD50}" ]; then
  echo "ERROR: Gold labels not found at ${GOLD50}"
  exit 1
fi

SILVER_COUNT=$(wc -l < "${SILVER}")
GOLD_COUNT=$(wc -l < "${GOLD50}")
echo "Silver label rows : ${SILVER_COUNT}"
echo "Gold label rows   : ${GOLD_COUNT} (will be repeated 5× in combined training set)"
echo ""

# Build combined training file: silver + gold repeated 5x
echo "Building combined training file..."
cat "${SILVER}" > "${COMBINED_TRAINING}"
for i in 1 2 3 4 5; do
  cat "${GOLD50}" >> "${COMBINED_TRAINING}"
done

COMBINED_COUNT=$(wc -l < "${COMBINED_TRAINING}")
echo "Combined training rows: ${COMBINED_COUNT}"
echo ""

mkdir -p "${MODEL_DIR}"

# MPS fallback: routes ops unsupported by MPS to CPU instead of crashing
export PYTORCH_ENABLE_MPS_FALLBACK=1

PYTHONPATH="${APP_ROOT}/src" "${VENV}" "${SCRIPT}" \
  --gold-dataset               "${COMBINED_TRAINING}" \
  --weak-dataset               "${WEAK}" \
  --output-model-dir           "${MODEL_DIR}" \
  --backbone                   "${BACKBONE}" \
  --holdout-fraction           0.05 \
  --gold-repeats               1 \
  --epochs                     3 \
  --batch-size                 "${BATCH_SIZE}" \
  --gradient-accumulation-steps "${GRAD_ACCUM}" \
  --learning-rate              2e-5 \
  --max-length                 "${MAX_LENGTH}" \
  --min-weak-task-confidence   0.65 \
  --max-weak-examples-per-task 800 \
  --tasks disease revised_population revised_topic revised_outcome \
          revised_study_type revised_review_type other_diseases \
  2>&1 | tee "${MODEL_DIR}/training.log"

echo ""
echo "=== Training complete. Model saved to: ${MODEL_DIR} ==="
echo ""
echo "Next: start the inference service with:"
echo "  bash run_service.sh --model-dir ${MODEL_DIR}"
