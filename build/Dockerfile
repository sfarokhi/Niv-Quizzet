FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/requirements.txt /app/scripts/requirements.txt
RUN pip install -r /app/scripts/requirements.txt

COPY src /app/src
COPY app.py /app/app.py
COPY scripts/entrypoint.sh /app/scripts/entrypoint.sh
COPY scripts/download_models.sh /app/scripts/download_models.sh

ENV PYTHONPATH=/app
ENV PROMPTS_DIR=/prompts
ENV API_HOST=0.0.0.0
ENV API_PORT=8080
ENV OLLAMA_HOST=http://host.docker.internal:11434
ENV OLLAMA_ASR_MODEL=hf.co/JamePeng2023/Qwen3-ASR-1.7B-GGUF:BF16
ENV OLLAMA_MODEL=gpt-oss:20b-cloud
ENV OLLAMA_EMBED_MODEL=all-minilm:l6-v2
ENV APP_MODE=api

RUN chmod +x /app/scripts/entrypoint.sh /app/scripts/download_models.sh

ENTRYPOINT ["sh", "/app/scripts/entrypoint.sh"]
