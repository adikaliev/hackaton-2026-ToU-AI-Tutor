# Базовый образ хакатона: llama.cpp (CPU) + Python + базовая модель Qwen3.5-0.8B в GGUF.
# Собирается GitHub Actions (.github/workflows/base-image.yml) и публикуется как
#   ghcr.io/pavlentiyys/ai-hackathon-base:latest
# Образ решения команды строится FROM этого образа (см. Dockerfile в корне).
FROM ubuntu:24.04

ARG LLAMA_TAG=b13075

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-pip curl ca-certificates libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Готовая CPU-сборка llama.cpp закреплённой версии — одна и та же у всех команд
RUN mkdir -p /opt/llama \
 && curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz" \
    | tar xz -C /opt/llama \
 && server="$(find /opt/llama -type f -name llama-server | head -n1)" \
 && chmod +x "$(dirname "$server")"/* \
 && ln -s "$(dirname "$server")" /opt/llama/bin-dir \
 && ln -s "$server" /usr/local/bin/llama-server

ENV LD_LIBRARY_PATH=/opt/llama/bin-dir \
    BASE_MODEL_PATH=/opt/models/base.gguf \
    LLAMA_TAG=${LLAMA_TAG}

# Зависимости сервиса шаблона
RUN pip3 install --no-cache-dir --break-system-packages \
    "fastapi>=0.110" "uvicorn>=0.29" "pydantic>=2.6" "requests>=2.31"

# Базовая модель без дообучения (q8_0), на случай если команда не положит свою
COPY model-base.gguf /opt/models/base.gguf

RUN llama-server --version
