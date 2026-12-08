# Production Dockerfile — compatible with Hugging Face Spaces (Docker SDK, UID 1000),
# Render, Railway, Fly.io, and local Docker (`docker build -t hr-policy-rag .`).

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GUARDRAIL_PROVIDER=safeguard

# Install dependencies as root for clean layer caching
WORKDIR /tmp/deps
COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Non-root UID 1000 user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app/src \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed

WORKDIR /home/user/app

COPY --chown=user:user src/ ./src/
COPY --chown=user:user data/ ./data/

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"7860\")}/')" || exit 1

CMD ["python", "src/hr_policy_rag/app.py"]
