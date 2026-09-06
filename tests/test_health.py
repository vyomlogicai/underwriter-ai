from fastapi.testclient import TestClient

from underwriter import __version__
from underwriter.api.main import create_app
from underwriter.llm.gemini import GeminiCompletionError


def test_root_lists_endpoints() -> None:
    client = TestClient(create_app())
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["version"] == __version__
    assert body["endpoints"]["health"] == "/health"
    assert body["endpoints"]["ready"] == "/ready"


def test_health_is_ok() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_ready_succeeds_when_vertex_ping_works(monkeypatch) -> None:
    def _ok(self):  # noqa: ANN001
        return {
            "model": "gemini-2.0-flash",
            "project": "demo-project",
            "location": "us-central1",
        }

    monkeypatch.setattr("underwriter.api.main.GeminiClient.ping", _ok)
    client = TestClient(create_app())
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["vertex"] is True
    assert body["flash_model"] == "gemini-2.0-flash"


def test_ready_is_503_when_vertex_unavailable(monkeypatch) -> None:
    def _fail(self):  # noqa: ANN001
        raise GeminiCompletionError("GCP_PROJECT is not set")

    monkeypatch.setattr("underwriter.api.main.GeminiClient.ping", _fail)
    client = TestClient(create_app())
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_ready"
