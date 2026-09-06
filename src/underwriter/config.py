"""Runtime configuration. Model IDs are pinned here and overridable via env."""

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Default Vertex model IDs. Override with dated revisions via env
# (e.g. GEMINI_FLASH_MODEL=gemini-2.0-flash-001).
DEFAULT_FLASH_MODEL = "gemini-2.0-flash"
DEFAULT_PRO_MODEL = "gemini-2.5-pro"
DEFAULT_LOCATION = "us-central1"


class Settings(BaseSettings):
    """Environment-backed settings for Vertex Gemini and the API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    gcp_project: str = Field(
        default="",
        validation_alias=AliasChoices("GCP_PROJECT", "GOOGLE_CLOUD_PROJECT"),
    )
    gcp_location: str = Field(
        default=DEFAULT_LOCATION,
        validation_alias=AliasChoices("GCP_LOCATION", "GOOGLE_CLOUD_LOCATION"),
    )
    gemini_flash_model: str = Field(
        default=DEFAULT_FLASH_MODEL,
        validation_alias=AliasChoices("GEMINI_FLASH_MODEL"),
    )
    gemini_pro_model: str = Field(
        default=DEFAULT_PRO_MODEL,
        validation_alias=AliasChoices("GEMINI_PRO_MODEL"),
    )

    @property
    def vertex_configured(self) -> bool:
        return bool(self.gcp_project)


@lru_cache
def get_settings() -> Settings:
    return Settings()
