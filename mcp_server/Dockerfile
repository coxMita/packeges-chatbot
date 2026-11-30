# syntax=docker/dockerfile:1.7
#
# MCP tool server: the analysis engine (fetch, features, LightGBM + SHAP, the
# CodeBERTa encoder for similarity, file scan, known-malware lookups) behind
# Streamable HTTP on :9000. Build from the repo root (it needs mcp_server/ and ml/):
#     docker build -f mcp_server/Dockerfile -t packeges-chatbot-mcp-tools .
#
# Trained artifacts (ml/models) and the dataset (data/) are NOT baked in: they
# are produced locally, are gitignored, and data/ holds live malware samples.
# docker-compose.yml mounts both read-only. The port is never published.

ARG PYTHON_VERSION=3.12

# ---- build: virtualenv with CPU-only torch, plus the encoder weights ---------
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# torch from its own index (the default PyPI wheel drags in ~2.5GB of CUDA),
# kept separate from the PyPI install so no package can be resolved from the
# wrong index.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1

COPY mcp_server/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt

# Bake the code encoder into the image so the container runs offline and a
# first request never waits on a download. Pinned to the revision the
# similarity index was embedded with: another revision means another vector
# space. (This repo ships pytorch_model.bin only, no safetensors.)
ARG ENCODER_REVISION=e93b5898cff07f03f1c1c09cde284d1b85962363
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('huggingface/CodeBERTa-small-v1', revision='${ENCODER_REVISION}', \
allow_patterns=['config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'pytorch_model.bin'])" \
 && mkdir -p /opt/hf/hub/models--huggingface--CodeBERTa-small-v1/refs \
 && printf '%s' "${ENCODER_REVISION}" > /opt/hf/hub/models--huggingface--CodeBERTa-small-v1/refs/main \
 && rm -rf /opt/hf/hub/.locks

# ---- runtime ------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

# libgomp: OpenMP runtime LightGBM links against. curl-free on purpose: the
# healthcheck uses Python's stdlib.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home \
            --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf

WORKDIR /app
COPY mcp_server/*.py mcp_server/
COPY ml/*.py ml/
RUN mkdir -p ml/models data \
 && python -m compileall -q mcp_server ml

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    NUMBA_CACHE_DIR=/tmp/numba \
    OMP_NUM_THREADS=6

USER app
EXPOSE 9000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/healthz', timeout=8)"]

# One worker: the models are loaded per process and analyses are serialised
# anyway (one package at a time, by design).
CMD ["uvicorn", "server:app", "--app-dir", "mcp_server", "--host", "0.0.0.0", "--port", "9000", \
     "--no-server-header", "--timeout-graceful-shutdown", "5"]
