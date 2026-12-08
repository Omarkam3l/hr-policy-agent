# Build from the repository root so requirements.txt, src/, and data/ are in context:
#   docker build -f src/hr_policy_rag/Dockerfile -t hr-policy-rag .
#   docker run --env-file .env -p 7860:7860 hr-policy-rag

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    PORT=7860 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GUARDRAIL_PROVIDER=safeguard

WORKDIR /app

# Install Python dependencies first for Docker layer caching
COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy application source and policy corpus (secrets stay out via .dockerignore)
COPY src/ ./src/
COPY data/ ./data/

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"7860\")}/')" || exit 1

CMD ["python", "src/hr_policy_rag/app.py"]
