"""Settings API schemas."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class WorkspaceSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace_name: str | None = Field(default=None, min_length=1, max_length=80)
    default_top_k: int | None = Field(default=None, strict=True, ge=1, le=20)

    @field_validator("workspace_name")
    @classmethod
    def clean_workspace_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Workspace name cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def require_an_update(self) -> "WorkspaceSettingsUpdate":
        if self.workspace_name is None and self.default_top_k is None:
            raise ValueError("Provide at least one setting to update.")
        return self


class WorkspaceSettingsResponse(BaseModel):
    workspace_name: str
    default_top_k: int
    ai_provider: str
    ai_model: str | None
    ai_temperature: float
    ai_configured: bool
    app_version: str
