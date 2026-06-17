#!/usr/bin/env bash
# run_service.sh
# Start the Annotation Model Service (FastAPI) locally.
#
# Usage — VaxScope only (no PubMedBERT model needed):
#   bash run_service.sh
#
# Usage — with PubMedBERT:
#   bash run_service.sh --model-dir outputs/models/longformer_v1_20260617_041909/finetuned_annotator
#
# Or set env var before running:
#   export ANNOTATION_MODEL_DIR=outputs/models/longformer_v1_xxx/finetuned_annotator
#   bash run_service.sh
#
# Environment variables:
#   ANNOTATION_MODEL_DIR    PubMedBERT checkpoint dir  (optional — /predict returns 503 without it)
#   VAXSCOPE_CHECKPOINT     VaxScope .pt file path      (default: auto-detected)
#   SERVICE_PORT            Port to listen on            (default: 8001)

set -euo pipefail

APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${APP_ROOT}/.venv/bin/python"
PORT="${SERVICE_PORT:-8001}"

# Parse flags
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) export ANNOTATION_MODEL_DIR="$2"; shift 2 ;;
    --port)      PORT="$2";                        shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

echo "=== Annotation Model Service ==="
if [[ -n "${ANNOTATION_MODEL_DIR:-}" ]]; then
  echo "PubMedBERT : ${ANNOTATION_MODEL_DIR}"
else
  echo "PubMedBERT : (not set — /predict will return 503; VaxScope /annotate still works)"
fi
echo "Port       : ${PORT}"
echo "Docs       : http://localhost:${PORT}/docs"
echo ""

export PYTHONPATH="${APP_ROOT}/src"

exec "${VENV}" -m uvicorn "annotation_modeling.app.main:app" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --workers 1
