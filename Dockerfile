# SenseAnnotation — production image
# CPU-only inference. torch 2.3.1 is pinned to avoid the 3 GB NVIDIA CUDA
# aarch64 wheels that PyTorch >= 2.4 pulls on ARM64 hosts.
#
# Build:
#   docker build -t sense-annotation:latest .
#
# Run (VaxScope only — checkpoint auto-downloads from HuggingFace Hub on first request):
#   docker run --rm -p 8001:8001 \
#     -v ~/.cache/huggingface:/root/.cache/huggingface \
#     sense-annotation:latest

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Layer 1: PyTorch (biggest dep, cached separately so app changes don't bust it)
COPY requirements-serve.txt ./requirements-serve.txt
RUN pip install --no-cache-dir -r requirements-serve.txt

# ── Layer 2: FastAPI serving stack (small, fast)
COPY requirements-app.txt ./requirements-app.txt
RUN pip install --no-cache-dir -r requirements-app.txt

# ── Layer 3: application source + package install
COPY pyproject.toml ./pyproject.toml
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps .

# ── Runtime environment
ENV PYTHONPATH=/app/src
ENV ANNOTATION_MODEL_DIR=""
ENV HF_HOME=/root/.cache/huggingface
ENV SERVICE_PORT=8001
ENV ABSTAIN_BELOW=0.45

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -sf "http://localhost:${SERVICE_PORT}/health" || exit 1

CMD uvicorn annotation_modeling.app.main:app \
    --host 0.0.0.0 \
    --port ${SERVICE_PORT} \
    --workers 1
