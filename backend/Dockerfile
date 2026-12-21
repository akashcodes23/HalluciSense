# ==========================================
# HalluciSense Production Dockerfile (Render / Docker)
# ==========================================

# ---------- Builder Stage ----------
FROM python:3.11-slim AS builder

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 && \
    grep -v '^--extra-index-url' requirements.txt > /tmp/requirements-pypi.txt && \
    PYTHONPATH=/install/lib/python3.11/site-packages pip install --no-cache-dir --prefix=/install -r /tmp/requirements-pypi.txt && \
    rm -f /tmp/requirements-pypi.txt && \
    if PYTHONPATH=/install/lib/python3.11/site-packages pip list | grep -iq nvidia; then \
        echo "ERROR: Unexpected CUDA/NVIDIA package detected in /install:" && \
        PYTHONPATH=/install/lib/python3.11/site-packages pip list | grep -i nvidia && \
        exit 1; \
    fi

# ---------- Runtime Stage ----------
FROM python:3.11-slim

WORKDIR /app

ENV APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=8000 \
    LOG_LEVEL=INFO \
    ENABLE_TRACING=true \
    ENABLE_DEBUG_API=true \
    ENABLE_STARTUP_WARMUP=false \
    API_VERSION=v1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=65536 \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    TRACE_DIR=/tmp/hallucisense/traces \
    MODEL_DIR=/tmp/hallucisense/models \
    FAISS_DIR=/tmp/hallucisense/faiss \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HALLUCISENSE_ENABLE_RERANKER=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

# Bake quantized NLI model weights at build time so runtime never downloads them
RUN mkdir -p /app/.cache/huggingface && \
    python -c "import platform; from transformers import AutoTokenizer; from optimum.onnxruntime import ORTModelForSequenceClassification; m = platform.machine().lower(); f = 'model_qint8_arm64.onnx' if m in ('arm64', 'aarch64') else 'model_quint8_avx2.onnx'; AutoTokenizer.from_pretrained('cross-encoder/nli-deberta-v3-small'); ORTModelForSequenceClassification.from_pretrained('cross-encoder/nli-deberta-v3-small', subfolder='onnx', file_name=f, provider='CPUExecutionProvider')"

# Non-root user
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /tmp/hallucisense/traces /tmp/hallucisense/models /tmp/hallucisense/faiss && \
    chown -R appuser:appuser /app /tmp/hallucisense

COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=30s \
    --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
