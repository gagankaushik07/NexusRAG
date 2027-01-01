from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.api.v1.routes import settings as settings_route
from app.core.config import settings as app_settings
from app.schemas.settings import WorkspaceSettingsUpdate
from app.services.workspace_settings import (
    WorkspaceSettingsError,
    get_workspace_preferences,
    resolve_top_k,
)


def isolate_workspace_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(app_settings, "processed_dir", tmp_path / "processed")


def test_settings_return_defaults_and_do_not_expose_credentials(
    monkeypatch, tmp_path
):
    isolate_workspace_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(app_settings, "gemini_api_key", "private-test-credential")

    response = settings_route.read_settings()

    assert response.workspace_name == "NexusRAG Workspace"
    assert response.default_top_k == 5
    assert response.ai_configured is True
    assert "gemini_api_key" not in response.model_dump()
    assert "private-test-credential" not in response.model_dump_json()


def test_settings_update_persists_preferences(monkeypatch, tmp_path):
    isolate_workspace_settings(monkeypatch, tmp_path)

    response = settings_route.update_settings(
        WorkspaceSettingsUpdate(
            workspace_name="Research Workspace",
            default_top_k=9,
        )
    )

    assert response.workspace_name == "Research Workspace"
    assert response.default_top_k == 9
    assert get_workspace_preferences().workspace_name == "Research Workspace"

    persisted = settings_route.read_settings()
    assert persisted.default_top_k == 9


def test_settings_reject_invalid_and_unsupported_values(monkeypatch, tmp_path):
    isolate_workspace_settings(monkeypatch, tmp_path)

    with pytest.raises(ValidationError):
        WorkspaceSettingsUpdate(workspace_name="   ", default_top_k=5)
    with pytest.raises(ValidationError):
        WorkspaceSettingsUpdate(workspace_name="Research", default_top_k=21)
    with pytest.raises(ValidationError):
        WorkspaceSettingsUpdate(gemini_api_key="private-test-credential")


def test_omitted_top_k_uses_persisted_default(monkeypatch, tmp_path):
    isolate_workspace_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "app.services.workspace_settings.get_workspace_preferences",
        lambda: SimpleNamespace(default_top_k=8),
    )

    assert resolve_top_k(5, was_provided=False) == 8


def test_explicit_top_k_is_preserved(monkeypatch, tmp_path):
    isolate_workspace_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "app.services.workspace_settings.get_workspace_preferences",
        lambda: SimpleNamespace(default_top_k=8),
    )

    assert resolve_top_k(3, was_provided=True) == 3


def test_bad_saved_settings_are_not_silently_replaced(monkeypatch, tmp_path):
    isolate_workspace_settings(monkeypatch, tmp_path)
    path = app_settings.processed_dir.parent / "workspace_settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(WorkspaceSettingsError, match="could not be read safely"):
        get_workspace_preferences()
