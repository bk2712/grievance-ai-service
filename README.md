---
title: Govt Grievance AI
emoji: 🧭
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Grievance AI Service

FastAPI microservice that classifies citizen grievances into:

- **Department** — one of 10 government departments (zero-shot via `facebook/bart-large-mnli`).
- **Priority** — LOW / MEDIUM / HIGH / CRITICAL, derived from sentiment + urgency-keyword heuristics.
- **Sentiment** — POSITIVE / NEUTRAL / NEGATIVE (DistilBERT SST-2).
- **Summary** — 1-2 sentence neutral paraphrase (`google/flan-t5-large`).
- **Image caption** — if an image URL is supplied, `Salesforce/blip-image-captioning-large` describes it and the caption is folded into the classification text.

Called server-to-server by the Spring backend using the `X-AI-Service-Token` shared secret.

---

## Quick start

```bash
# 1. Install dependencies (CPU-only PyTorch is fine for dev)
python -m venv venv
venv\Scripts\activate            # PowerShell: venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure
copy .env.example .env            # then edit AI_SERVICE_TOKEN

# 3. Run
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

First boot downloads ~5 GB of model weights into the HuggingFace cache
(`~/.cache/huggingface/`). Subsequent starts are much faster.

OpenAPI docs: <http://localhost:8000/docs>
Metrics: <http://localhost:8000/metrics>
Health: <http://localhost:8000/healthz> / `/readyz`

---

## Contract

### `POST /api/v1/analyze`

**Headers**

| Header | Value |
|---|---|
| `Content-Type` | `application/json` |
| `X-AI-Service-Token` | Shared secret matching `AI_SERVICE_TOKEN` |

**Request body**

```json
{
  "grievanceId": "7a8b7c9d-1234-4abc-9def-000000000001",
  "title": "Sewage overflow on Gandhi Road",
  "description": "The main manhole near the bus stand has been overflowing for three days...",
  "imageUrl": "https://res.cloudinary.com/example/image/upload/v1/sewage.jpg"
}
```

`imageUrl` is optional. If supplied, the service downloads it (size-capped at 10 MB, 10 s timeout). Any failure in the image path is logged and the request proceeds without the caption.

**Response (200)**

```json
{
  "suggestedDepartment": "SANITATION",
  "suggestedPriority": "HIGH",
  "sentiment": "NEGATIVE",
  "summary": "A manhole near the Gandhi Road bus stand has been overflowing for three days, posing a health risk.",
  "confidence": 0.87
}
```

**Error responses** follow a minimal RFC 7807 shape:

```json
{
  "type": "about:blank",
  "title": "Unprocessable Entity",
  "status": 422,
  "detail": "Request body failed validation",
  "instance": "http://.../api/v1/analyze",
  "request_id": "7f3a..."
}
```

---

## Operations

| Concern | How it's handled |
|---|---|
| **Auth** | `X-AI-Service-Token` header, verified with `secrets.compare_digest`. 401 on missing/wrong. |
| **Rate limiting** | 60 req/min/token via `slowapi`. Tokens are bucketed by first 16 chars so logs never leak the full secret. |
| **Caching** | sha256(title + description + imageUrl) → Redis for 24 h. If Redis is unreachable the service logs a warning and runs cache-less. |
| **Model loading** | All four models load in the FastAPI `lifespan` at startup, not at import time. `/readyz` returns 503 until loading finishes. |
| **Async** | Every blocking inference call is wrapped in `asyncio.to_thread`; department + sentiment + summary fan out via `asyncio.gather`. |
| **Observability** | Structured JSON logs on stdout with per-request `request_id`. Prometheus metrics at `/metrics`. |
| **Errors** | Global handlers for `RequestValidationError`, `RateLimitExceeded`, and unhandled exceptions return RFC 7807-ish JSON. |

---

## Testing

```bash
pip install -e ".[dev]"       # or: pip install pytest pytest-asyncio httpx
pytest
```

Tests mock the classifier service and never download real model weights.

---

## Environment variables

See `.env.example` for the full list. The important ones:

| Var | Default | Purpose |
|---|---|---|
| `AI_SERVICE_TOKEN` | `change-me-in-production` | Shared secret with Spring backend |
| `REDIS_URL` | `redis://localhost:6379/0` | Cache endpoint |
| `CACHE_ENABLED` | `true` | Set `false` to disable caching entirely |
| `CACHE_TTL_SECONDS` | `86400` | Response cache TTL |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-token request ceiling |
| `MODEL_DEVICE` | `-1` | `-1`=CPU, `0`=first GPU |
| `IMAGE_DOWNLOAD_MAX_BYTES` | `10485760` | 10 MB cap |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## Project layout

```
grievance-ai-service/
  app/
    main.py                 FastAPI factory + lifespan
    config.py               pydantic-settings
    deps.py                 DI providers (classifier, cache)
    core/
      cache.py              Async Redis helper (safe fallback)
      logging.py            Structured JSON logging
      security.py           X-AI-Service-Token verification
    routes/
      analyze.py            POST /api/v1/analyze
      health.py             /healthz, /readyz
    schemas/
      analyze.py            Pydantic v2 request/response + ProblemDetail
    services/
      classifier.py         Orchestrates the four models
  models/
    vision_caption.py       BLIP (lazy)
    report_generator.py     FLAN-T5 (lazy)
    department_classifier.py  BART-MNLI zero-shot (lazy)
    sentiment_classifier.py   DistilBERT SST-2 (lazy)
  tests/
    conftest.py             Fixtures mocking the classifier
    test_analyze.py         HTTP-level tests of /api/v1/analyze
    test_classifier.py      Unit tests of ClassifierService
```
