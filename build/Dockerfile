FROM python:3.11-slim

WORKDIR /app

ARG BUILD_SHA=dev
LABEL org.nivquizzet.build_sha="${BUILD_SHA}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/requirements.txt /app/scripts/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/scripts/requirements.txt

COPY src /app/src
COPY app.py /app/app.py
COPY scripts/entrypoint.sh /app/scripts/entrypoint.sh
COPY scripts/download_models.sh /app/scripts/download_models.sh

ENV PYTHONPATH=/app
ENV PROMPTS_DIR=/prompts
ENV API_HOST=0.0.0.0
ENV API_PORT=8080
ENV OLLAMA_HOST=http://host.docker.internal:11434
ENV OLLAMA_ASR_MODEL=hf.co/mradermacher/Qwen3-ASR-0.6B-GGUF:Q6_K
ENV OLLAMA_MODEL=gpt-oss:20b-cloud
ENV OLLAMA_EMBED_MODEL=all-minilm:l6-v2
ENV APP_MODE=api

RUN chmod +x /app/scripts/entrypoint.sh /app/scripts/download_models.sh

ENTRYPOINT ["sh", "/app/scripts/entrypoint.sh"]
