"""Workspace settings and safe runtime configuration information."""

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.schemas.settings import (
    WorkspaceSettingsResponse,
    WorkspaceSettingsUpdate,
)
from app.services.workspace_settings import (
    WorkspaceSettingsError,
    get_workspace_preferences,
    update_workspace_preferences,
)

router = APIRouter(prefix="/settings", tags=["Settings"])


def _response() -> WorkspaceSettingsResponse:
    preferences = get_workspace_preferences()
    provider = settings.llm_provider.strip().lower()
    model = settings.gemini_model if provider == "gemini" else None
    configured = provider == "gemini" and bool(settings.gemini_api_key.strip())

    return WorkspaceSettingsResponse(
        workspace_name=preferences.workspace_name,
        default_top_k=preferences.default_top_k,
        ai_provider=provider,
        ai_model=model,
        ai_temperature=settings.llm_temperature,
        ai_configured=configured,
        app_version=settings.app_version,
    )


@router.get("/", response_model=WorkspaceSettingsResponse)
def read_settings() -> WorkspaceSettingsResponse:
    """Return saved workspace preferences and non-secret runtime details."""
    try:
        return _response()
    except WorkspaceSettingsError as exc:
        raise HTTPException(
            status_code=500,
            detail="Workspace settings are unavailable.",
        ) from exc


@router.patch("/", response_model=WorkspaceSettingsResponse)
def update_settings(
    request: WorkspaceSettingsUpdate,
) -> WorkspaceSettingsResponse:
    """Persist allowed workspace preferences without accepting credentials."""
    try:
        update_workspace_preferences(
            workspace_name=request.workspace_name,
            default_top_k=request.default_top_k,
        )
        return _response()
    except WorkspaceSettingsError as exc:
        raise HTTPException(
            status_code=500,
            detail="Workspace settings could not be saved.",
        ) from exc
