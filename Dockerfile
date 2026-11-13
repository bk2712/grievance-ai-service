# Hugging Face Spaces Docker runtime for the FastAPI AI service.
#
# Spaces requires port 7860 and runs as uid 1000.
# The Space's persistent filesystem caches HuggingFace model weights across
# restarts, so only the first boot pays the ~3.5 GB download tax.

FROM python:3.11-slim

# System libs some HF model backends need at import time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# Spaces convention: run as uid 1000 named `user`.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface

WORKDIR $HOME/app

COPY --chown=user:user pyproject.toml requirements.txt ./
RUN pip install --user --no-cache-dir -e .

COPY --chown=user:user . .

# Spaces expects 7860. Models load on FastAPI lifespan startup — allow time.
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
