# NexusRAG frontend

React 19 and TypeScript single-page application built with Vite.

## Run locally

```bash
npm ci
npm run dev
```

The development server uses `http://localhost:8000/api/v1` by default. Set `VITE_API_BASE_URL` to a different API base URL when needed; include `/api/v1` in the value. This variable is public browser configuration and must not contain credentials.

## Production build

```bash
npm run build
npm run preview
```

The production files are written to `dist/`. The FastAPI backend and its PostgreSQL, Qdrant, Gemini, CORS, and filesystem configuration are documented in the root [README](../README.md).
