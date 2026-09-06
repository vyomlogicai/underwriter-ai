"""Shared LLM schemas and graph dependencies for underwriting agents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from underwriter.bop.guidelines import GuidelineIndex
from underwriter.config import Settings
from underwriter.llm.gemini import GeminiClient
from underwriter.rules.engine import RulesEngine


class LLMClient(Protocol):
    def complete_json(
        self,
        prompt: str,
        schema: Mapping[str, Any] | type[BaseModel],
        model: str | None = None,
    ) -> dict[str, Any]: ...


class AppetiteLLMResult(BaseModel):
    appetite: Literal["IN_APPETITE", "OUT_OF_APPETITE", "UNCLEAR"]
    reason: str
    citation: str = ""


class CompletenessLLMResult(BaseModel):
    has_compliance_disclaimer: bool
    quote: str = ""


class TpdLLMResult(BaseModel):
    tpd_finding: Literal["REVEALS_VIOLATION", "CONFIRMS_CLEAN", "STILL_AMBIGUOUS"]
    reason: str


class CriticLLMResult(BaseModel):
    decision: Literal["ACCEPT", "REFER_TO_HUMAN"]
    specific_missing_exclusion: str = ""
    reason: str
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


@dataclass
class GraphDeps:
    settings: Settings
    rules: RulesEngine
    guidelines: GuidelineIndex
    llm: GeminiClient | LLMClient | None = None

    def complete_json(
        self,
        prompt: str,
        schema: Mapping[str, Any] | type[BaseModel],
        model: str | None = None,
    ) -> dict[str, Any]:
        if self.llm is None:
            raise RuntimeError("No LLM client configured")
        return self.llm.complete_json(prompt, schema, model)
