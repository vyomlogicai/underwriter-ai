"""Runtime configuration. Model IDs are pinned here and overridable via env."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Default Vertex model IDs. Override with dated revisions via env
# (e.g. GEMINI_FLASH_MODEL=gemini-2.0-flash-001).
DEFAULT_FLASH_MODEL = "gemini-2.0-flash"
DEFAULT_PRO_MODEL = "gemini-2.5-pro"
DEFAULT_LOCATION = "us-central1"
DEFAULT_AUTO_ACCEPT_THRESHOLD = 0.90
DEFAULT_LOGISTIC_THRESHOLD = 1.75


def repo_root() -> Path:
    """underwriter-ai/ — two levels up from this file (src/underwriter/config.py)."""
    return Path(__file__).resolve().parents[2]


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
    auto_accept_threshold: float = Field(
        default=DEFAULT_AUTO_ACCEPT_THRESHOLD,
        validation_alias=AliasChoices("AUTO_ACCEPT_THRESHOLD"),
    )
    logistic_threshold: float = Field(
        default=DEFAULT_LOGISTIC_THRESHOLD,
        validation_alias=AliasChoices("LOGISTIC_THRESHOLD"),
    )
    appetite_rules_dir: str = Field(
        default="",
        validation_alias=AliasChoices("APPETITE_RULES_DIR"),
    )
    ledger_dir: str = Field(
        default="",
        validation_alias=AliasChoices("LEDGER_DIR"),
    )
    bop_data_dir: str = Field(
        default="",
        validation_alias=AliasChoices("BOP_DATA_DIR"),
    )

    @property
    def vertex_configured(self) -> bool:
        return bool(self.gcp_project)

    @property
    def rules_path(self) -> Path:
        if self.appetite_rules_dir:
            return Path(self.appetite_rules_dir)
        return repo_root() / "appetite_rules"

    @property
    def ledger_path(self) -> Path:
        if self.ledger_dir:
            return Path(self.ledger_dir)
        return repo_root() / "ledger"

    @property
    def bop_dataset_path(self) -> Path:
        if self.bop_data_dir:
            return Path(self.bop_data_dir)
        return repo_root() / "datasets" / "bop"


@lru_cache
def get_settings() -> Settings:
    return Settings()
