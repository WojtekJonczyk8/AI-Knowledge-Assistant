# The API: FastAPI + the models. Build context is the project root.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# 1. CPU-only PyTorch, first, from PyTorch's own index. From PyPI the Linux wheel drags in about
#    2 GB of CUDA libraries that a CPU-only server never uses. requirements.txt pins the same
#    version (2.2.2), so the next step sees it as already installed.
RUN pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu

# 2. Everything else. Copied alone so this slow layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3. The two models, downloaded now and stored in the image. A container then starts without
#    internet and without a download on first use.
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 4. The code. stage7 imports stage3 and stage5 by relative path, so all three sit under /app,
#    and the server must run from /app.
COPY stage3 stage3
COPY stage5 stage5
COPY stage7 stage7

# Run as a normal user. /data holds the document registry and uploads (a volume in compose).
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV APP_DATA_DIR=/data
EXPOSE 8000

# 0.0.0.0: reachable from other containers (the default 127.0.0.1 is only the container itself).
CMD ["uvicorn", "main:build_app", "--factory", "--app-dir", "stage7", "--host", "0.0.0.0", "--port", "8000"]
