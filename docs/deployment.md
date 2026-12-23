# Deployment Guide

## 1. Local Development Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Generate and validate the synthetic dataset:

```bash
python -m src.dataset.generator
python -m src.dataset.validator
```

Run the backend and frontend locally:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
streamlit run ui/app.py --server.port 8501
```

## 2. Docker Compose Production Deployment

```bash
docker compose up --build -d
```

Services started:
- `postgres` (`5432`): PostgreSQL 16 with persistent volume `pgdata` and `pg_isready` healthcheck.
- `backend` (`8000`): FastAPI service connected to PostgreSQL, persistent `chroma_data` and `upload_data` volumes, `/health` probe.
- `frontend` (`8501`): Streamlit review dashboard connected to `http://backend:8000`.

Verify health:

```bash
curl http://localhost:8000/health
```

## OCR Setup

The Docker image includes Tesseract. For a local Windows host:

1. Install Tesseract OCR and add `C:\Program Files\Tesseract-OCR` to `PATH`, or set `TESSERACT_CMD` to the full `tesseract.exe` path.
2. Verify it from PowerShell with `tesseract --version`.
3. Verify the project reports OCR readiness through `GET /health`; the `ocr.available` field should be `true`.

If OCR is unavailable, ingestion continues with embedded text and marks low-text pages with `ocr_status="unavailable"`. It does not fabricate scanned-page extraction values.
