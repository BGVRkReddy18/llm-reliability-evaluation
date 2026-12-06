# LLM Checkpoint — read-only public demo image.
#
# Serves the dashboard and API with DEMO_MODE on: every request that would
# change data is refused, and a snapshot of real benchmark runs is loaded at
# startup. Port 7860 is the Hugging Face Spaces default; override with PORT.
#
#   docker build -t llm-checkpoint .
#   docker run --rm -p 7860:7860 llm-checkpoint      # http://localhost:7860
#
# To run the full, writable app instead: docker run -e DEMO_MODE=false ...

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces runs containers as user 1000.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/llm-checkpoint

COPY requirements.txt .
RUN grep -v -i pytest requirements.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

COPY app ./app
COPY datasets ./datasets
COPY prompts ./prompts
COPY demo ./demo

USER app

ENV DEMO_MODE=true \
    DATABASE_PATH=/tmp/llm_checkpoint.db \
    REPO_URL=https://github.com/BGVRkReddy18/llm-reliability-evaluation \
    LOG_LEVEL=INFO \
    PORT=7860

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=4)" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
