"""Persistent, non-secret workspace preferences."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

from app.core.config import settings

_lock = RLock()


class WorkspaceSettingsError(RuntimeError):
    """Raised when workspace preferences cannot be safely read or saved."""


@dataclass(frozen=True, slots=True)
class WorkspacePreferences:
    workspace_name: str = "NexusRAG Workspace"
    default_top_k: int = 5


def _settings_path() -> Path:
    """Keep preferences beside processed data, separate from document records."""
    return settings.processed_dir.parent / "workspace_settings.json"


def _validated_preferences(payload: dict[str, Any]) -> WorkspacePreferences:
    if set(payload) - {"workspace_name", "default_top_k"}:
        raise ValueError("Workspace settings contain unsupported fields.")

    name = payload.get("workspace_name", "NexusRAG Workspace")
    top_k = payload.get("default_top_k", 5)

    if not isinstance(name, str):
        raise TypeError("workspace_name must be a string.")
    name = name.strip()
    if not name or len(name) > 80:
        raise ValueError("workspace_name must contain 1 to 80 characters.")

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("default_top_k must be an integer.")
    if not 1 <= top_k <= 20:
        raise ValueError("default_top_k must be between 1 and 20.")

    return WorkspacePreferences(workspace_name=name, default_top_k=top_k)


def get_workspace_preferences() -> WorkspacePreferences:
    """Read preferences, returning stable defaults before the first save."""
    path = _settings_path()
    with _lock:
        if not path.exists():
            return WorkspacePreferences()

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("Workspace settings must be a JSON object.")
            return _validated_preferences(payload)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise WorkspaceSettingsError(
                "Stored workspace settings could not be read safely."
            ) from exc


def resolve_top_k(requested_top_k: int, was_provided: bool) -> int:
    """Use an explicit request value or the saved workspace default."""
    if was_provided:
        return requested_top_k
    return get_workspace_preferences().default_top_k


def update_workspace_preferences(
    *,
    workspace_name: str | None = None,
    default_top_k: int | None = None,
) -> WorkspacePreferences:
    """Validate and atomically persist the supplied editable preferences."""
    path = _settings_path()
    with _lock:
        current = get_workspace_preferences()
        payload: dict[str, Any] = {
            "workspace_name": (
                current.workspace_name
                if workspace_name is None
                else workspace_name
            ),
            "default_top_k": (
                current.default_top_k
                if default_top_k is None
                else default_top_k
            ),
        }

        try:
            updated = _validated_preferences(payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_name: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as stream:
                    temporary_name = stream.name
                    json.dump(
                        {
                            "workspace_name": updated.workspace_name,
                            "default_top_k": updated.default_top_k,
                        },
                        stream,
                        ensure_ascii=False,
                        indent=2,
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary_name, path)
            finally:
                if temporary_name and os.path.exists(temporary_name):
                    os.unlink(temporary_name)
        except (OSError, TypeError, ValueError) as exc:
            raise WorkspaceSettingsError(
                "Workspace settings could not be saved."
            ) from exc

        return updated
