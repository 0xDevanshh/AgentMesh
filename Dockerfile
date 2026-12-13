# Backend image for Render's free tier (512 MB RAM, 0.1 CPU): FastAPI + the in-process job
# worker, EMBEDDER=onnx (all-MiniLM-L6-v2 through onnxruntime, no PyTorch).
#   docker build -t agent-network-api .
#   docker run --env-file .env -e PORT=8000 -p 8000:8000 agent-network-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    EMBEDDER=onnx \
    ONNX_MODEL_DIR=/app/data/models/all-MiniLM-L6-v2-onnx

WORKDIR /app

# Dependencies first: this layer only rebuilds when the requirements change.
COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt

# The ONNX model is baked into the image (pinned revision, SHA-256 checked), so startup never
# downloads anything. Run as a plain file: it needs only httpx at build time.
COPY scripts/fetch_onnx_model.py /tmp/fetch_onnx_model.py
RUN python /tmp/fetch_onnx_model.py "$ONNX_MODEL_DIR" && rm /tmp/fetch_onnx_model.py

COPY alembic.ini ./
COPY migrations ./migrations
COPY app ./app
COPY data/taxonomy_relations.yaml ./data/taxonomy_relations.yaml
COPY data/seed/agents.json ./data/seed/agents.json
COPY docker/start.sh ./start.sh

# Non-root at runtime; the app writes nothing to disk (Render's filesystem is ephemeral anyway).
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app && chmod 0755 start.sh
USER app

# Render sets $PORT; 8000 is the local default.
EXPOSE 8000
CMD ["./start.sh"]
