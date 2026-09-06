from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from underwriter.config import Settings
from underwriter.llm.gemini import GeminiClient, GeminiCompletionError, complete_json


class TinySchema(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)


class _FakeModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):  # noqa: ANN003
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text)

    def get(self, model: str):
        return SimpleNamespace(name=model)


class _FakeClient:
    def __init__(self, text: str = '{"label":"ok","score":0.95}') -> None:
        self.models = _FakeModels(text)


def _client(text: str = '{"label":"ok","score":0.95}') -> GeminiClient:
    settings = Settings(
        gcp_project="demo-project",
        gcp_location="us-central1",
        gemini_flash_model="gemini-2.0-flash",
        gemini_pro_model="gemini-2.5-pro",
    )
    return GeminiClient(settings=settings, client=_FakeClient(text))


def test_complete_json_parses_tiny_schema() -> None:
    result = complete_json(
        "Classify this snippet.",
        TinySchema,
        model="gemini-2.0-flash",
        client=_client(),
    )
    assert result == {"label": "ok", "score": 0.95}


def test_complete_json_accepts_json_schema_dict() -> None:
    schema = {
        "type": "object",
        "properties": {"label": {"type": "string"}, "score": {"type": "number"}},
        "required": ["label", "score"],
    }
    result = _client().complete_json("prompt", schema, model="gemini-2.5-pro")
    assert result["label"] == "ok"
    assert result["score"] == 0.95


def test_complete_json_rejects_invalid_json() -> None:
    with pytest.raises(GeminiCompletionError, match="not valid JSON"):
        _client(text="not-json").complete_json("prompt", TinySchema)


def test_complete_json_rejects_empty_response() -> None:
    with pytest.raises(GeminiCompletionError, match="empty"):
        _client(text="").complete_json("prompt", TinySchema)


def test_ping_requires_project() -> None:
    client = GeminiClient(settings=Settings(gcp_project=""), client=_FakeClient())
    with pytest.raises(GeminiCompletionError, match="GCP_PROJECT"):
        client.ping()


def test_ping_resolves_flash_model() -> None:
    info = _client().ping()
    assert info["model"] == "gemini-2.0-flash"
    assert info["project"] == "demo-project"
