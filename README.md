# NexusRAG

NexusRAG is a document knowledge workspace built with FastAPI, React, Qdrant, and Google Gemini. It ingests PDF and DOCX files, builds searchable chunks, combines dense and BM25 retrieval with cross-encoder reranking, and returns grounded answers with source passages.

## Features

- Document upload, parsing, chunking, indexing, listing, and deletion
- Hybrid vector and BM25 retrieval with cross-encoder reranking
- AI Workspace with source-grounded answers through Gemini
- Retrieval Explorer for inspecting candidates, scores, and reranked results
- Knowledge Universe graph extraction and visualization
- Workspace analytics and persisted settings

## Requirements

- Python 3.12
- Node.js 20 or newer
- Docker Compose
- A Gemini API key for generated answers and graph extraction

## Local setup

Start PostgreSQL and Qdrant:

```bash
docker compose up -d
```

Configure the backend and install its dependencies:

```bash
cp backend/.env.example backend/.env
python3.12 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
```

Set `GEMINI_API_KEY` in `backend/.env` before using generation or graph extraction. The local Compose database values are for development only.

Run the API from the repository root:

```bash
backend/.venv/bin/python -m uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

In another terminal, start the frontend:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. The API runs at `http://localhost:8000`, with interactive API documentation at `/docs`.

## Configuration

Backend values are loaded from environment variables or `backend/.env`:

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | PostgreSQL connection URL |
| `QDRANT_URL` | Qdrant endpoint |
| `QDRANT_API_KEY` | Optional Qdrant Cloud credential; leave empty for local Qdrant |
| `QDRANT_COLLECTION` | Vector collection name |
| `CORS_ORIGINS` | JSON array of allowed browser origins |
| `LLM_PROVIDER` | Configured provider (`gemini`) |
| `GEMINI_API_KEY` | Gemini credential; never place it in frontend variables |
| `GEMINI_MODEL` | Gemini model name |
| `LLM_TEMPERATURE` | Generation temperature from 0 to 2 |
| `MAX_UPLOAD_MB` | Maximum upload size |

The frontend accepts `VITE_API_BASE_URL`, including the `/api/v1` path. Its default is `http://localhost:8000/api/v1`.

## Tests and checks

From `backend/`, run the backend tests with:

```bash
.venv/bin/python -m pytest -q
```

The live Qdrant persistence check writes uniquely named temporary points and removes them after verification:

```bash
.venv/bin/python -m scripts.test_live_qdrant_persistence
```

From `frontend/`, run the TypeScript production build and lint check:

```bash
npm run build
npm run lint
```

## Public deployment requirements

The current API has no authentication. Its document endpoints allow uploads and deletion, so an unauthenticated public deployment is a shared workspace that any visitor can modify. Add an authentication and access-control layer before using it with private documents.

Uploaded source files, processed document metadata, graph data, and workspace settings use the backend filesystem. A host must provide persistent storage for those paths or the application must be adapted to durable object storage. Qdrant and PostgreSQL also need provisioned endpoints. Store `GEMINI_API_KEY`, `QDRANT_API_KEY`, and database credentials in the hosting provider's secret settings, never in this repository or frontend configuration.

The repository does not currently include a hosted deployment blueprint. Free hosting plans can sleep, impose usage limits, or discard local files; verify current plan behavior and persistence before publishing a public instance.

## License

No license has been specified for this repository.
