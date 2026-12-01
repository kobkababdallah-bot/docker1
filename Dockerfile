# Production Dockerfile for NovaTel Multi-Agent AI App (100% Offline Local HF + LangGraph)
FROM python:3.11-slim

# Prevent Python bytecode files, force unbuffered logs, and enforce HF offline mode
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PORT=5000

WORKDIR /app

# Install minimal runtime OS libraries (libgomp1 required by FAISS/PyTorch on CPU, curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user (UID 1000 aligns cleanly with Hugging Face Docker Spaces)
RUN useradd --create-home --uid 1000 --shell /bin/bash appuser

# Install CPU-only PyTorch first (avoids multi-GB CUDA wheels), then project dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code, telecom docs, templates, and pre-downloaded local models/FAISS index
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser data/ ./data/
COPY --chown=appuser:appuser templates/ ./templates/
COPY --chown=appuser:appuser models/ ./models/
COPY --chown=appuser:appuser .env.example ./.env

# Drop root privileges
USER appuser

EXPOSE 5000

# Give CPU model startup enough time before marking container unhealthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT}/health" || exit 1

# Single Gunicorn worker + 2 threads so the local LLM loads ONCE in RAM.
# --timeout 300 accommodates multi-step CPU agent runs (RAG + Web Search + Writer).
CMD ["sh", "-c", "gunicorn --workers 1 --threads 2 --timeout 300 --graceful-timeout 30 --bind 0.0.0.0:${PORT} app.main:app"]
