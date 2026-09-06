"""Thin Vertex Gemini client: JSON completions with a response schema.

Uses the Google Gen AI SDK (`google-genai`) against Vertex AI. The older
`vertexai.generative_models` surface was removed after 2026-06-24.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from underwriter.config import Settings, get_settings


class GeminiCompletionError(RuntimeError):
    """Raised when a Gemini JSON completion fails or is unusable."""


class GeminiClient:
    """Vertex-backed Gemini wrapper used by extract/classify (Flash) and decide (Pro)."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client

    def _build_client(self) -> Any:
        kwargs: dict[str, Any] = {"vertexai": True}
        if self.settings.gcp_project:
            kwargs["project"] = self.settings.gcp_project
        if self.settings.gcp_location:
            kwargs["location"] = self.settings.gcp_location
        return genai.Client(**kwargs)

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    def complete_json(
        self,
        prompt: str,
        schema: Mapping[str, Any] | type[BaseModel],
        model: str | None = None,
    ) -> dict[str, Any]:
        """Generate a JSON object that conforms to ``schema``.

        ``schema`` may be a JSON Schema dict or a Pydantic v2 model class.
        ``model`` defaults to the pinned Flash model (extract/classify).
        """
        model_name = model or self.settings.gemini_flash_model
        response_schema: Any
        pydantic_cls: type[BaseModel] | None = None
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            pydantic_cls = schema
            response_schema = schema
        else:
            response_schema = dict(schema)

        try:
            response = self._get_client().models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=0.0,
                ),
            )
        except Exception as exc:
            raise GeminiCompletionError(f"Gemini generate_content failed: {exc}") from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise GeminiCompletionError("Gemini returned an empty response")

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GeminiCompletionError(f"Gemini response was not valid JSON: {exc}") from exc

        if not isinstance(payload, dict):
            raise GeminiCompletionError("Gemini JSON response must be an object")

        if pydantic_cls is not None:
            return pydantic_cls.model_validate(payload).model_dump()
        return payload

    def ping(self) -> dict[str, str]:
        """Resolve the Flash model on Vertex to confirm credentials and connectivity."""
        if not self.settings.vertex_configured:
            raise GeminiCompletionError("GCP_PROJECT is not set")
        model_name = self.settings.gemini_flash_model
        try:
            self._get_client().models.get(model=model_name)
        except Exception as exc:
            raise GeminiCompletionError(f"Vertex ping failed: {exc}") from exc
        return {
            "model": model_name,
            "project": self.settings.gcp_project,
            "location": self.settings.gcp_location,
        }


def complete_json(
    prompt: str,
    schema: Mapping[str, Any] | type[BaseModel],
    model: str | None = None,
    *,
    client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Module-level protocol: ``complete_json(prompt, schema, model)``."""
    return (client or GeminiClient()).complete_json(prompt, schema, model)
