from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.routes.documents import router as documents_router
from app.api.v1.routes.analytics import router as analytics_router
from app.api.v1.routes.health import router as health_router
from app.api.v1.routes.knowledge_graph import router as knowledge_graph_router
from app.api.v1.routes.query import router as query_router
from app.api.v1.routes.retrieval import router as retrieval_router
from app.api.v1.routes.settings import router as settings_router
from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    description=(
        "Enterprise Knowledge Intelligence Platform "
        "powered by Retrieval-Augmented Generation."
    ),
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(analytics_router, prefix="/api/v1")
app.include_router(query_router, prefix="/api/v1")
app.include_router(retrieval_router, prefix="/api/v1")
app.include_router(knowledge_graph_router, prefix="/api/v1")
app.include_router(settings_router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "project": "NexusRAG",
        "status": "running",
        "version": settings.app_version,
    }
