from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.db.postgres import engine
from app.db.qdrant import qdrant_client

router = APIRouter(tags=["Health"])


@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "NexusRAG API",
    }


@router.get("/health/dependencies")
def check_dependencies():
    checks = {}

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        checks["postgresql"] = "connected"
    except Exception as exc:  # noqa: BLE001
        checks["postgresql"] = "unavailable"
        print(f"PostgreSQL health check failed: {exc}")

    try:
        qdrant_client.get_collections()
        checks["qdrant"] = "connected"
    except Exception as exc:  # noqa: BLE001
        checks["qdrant"] = "unavailable"
        print(f"Qdrant health check failed: {exc}")

    healthy = all(value == "connected" for value in checks.values())

    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "healthy" if healthy else "degraded",
            "dependencies": checks,
        },
    )
