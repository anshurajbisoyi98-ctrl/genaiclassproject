# Contact Intelligence API

A FastAPI application for storing contacts and searching them with hybrid
keyword/vector retrieval, reranking, and Gemini-generated answers.

## Setup

Use Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` before starting the API. Contact records and the
vector index are stored locally by default and are excluded from version
control.

## Run

```bash
uvicorn contact_api:app --reload
```

The API provides `GET /health`, `POST /contacts`, `POST /contacts/{contact_id}/notes`,
and `POST /contacts/ask`.

Run `python demo_contacts.py` to load fictional sample contacts and try a few
search queries.
