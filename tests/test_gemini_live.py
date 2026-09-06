"""Optional live Vertex call. Skipped unless GCP_PROJECT is set.

    pytest -m integration
"""

import pytest
from pydantic import BaseModel, Field

from underwriter.config import get_settings
from underwriter.llm.gemini import complete_json


class TinySchema(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)


@pytest.mark.integration
def test_live_complete_json_tiny_schema() -> None:
    settings = get_settings()
    if not settings.vertex_configured:
        pytest.skip("GCP_PROJECT is not set")

    result = complete_json(
        "Return label='ok' and score=0.9. Do not add other keys.",
        TinySchema,
        model=settings.gemini_flash_model,
    )
    assert result["label"]
    assert 0.0 <= float(result["score"]) <= 1.0
