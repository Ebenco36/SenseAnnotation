#!/bin/bash
# run_silver_labels.sh
# Generates silver labels using local Ollama gemma3:12b.
# Reads data from SenseBackend, writes output back to SenseBackend.
# Auto-started by macOS Launch Agent on every boot.

APP_ROOT="/Users/awotoroebenezer/Desktop/SenseAnnotation"
SENSE_DATA="/Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs"

export PYTHONPATH="${APP_ROOT}/src"

echo "$(date): Silver label job starting..."

# Wait for Ollama to be available
echo "$(date): Waiting for Ollama..."
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    sleep 10
done
echo "$(date): Ollama ready."

# Run annotation with caffeinate to prevent sleep
exec caffeinate -i \
    "${APP_ROOT}/.venv/bin/python" -u "${APP_ROOT}/scripts/generate_silver_labels_llm.py" \
    --candidates  "${SENSE_DATA}/all_db_candidates_full.jsonl" \
    --texts       "${SENSE_DATA}/document_backed_training_texts_all.csv" \
    --output      "${SENSE_DATA}/annotation_silver_gemma3.jsonl" \
    --gold-examples "${SENSE_DATA}/annotation_gold_my50.jsonl" \
    --ollama \
    --ollama-model gemma3:12b
