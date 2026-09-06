"""FastAPI skeleton: liveness and Vertex readiness."""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from underwriter import __version__
from underwriter.config import get_settings
from underwriter.llm.gemini import GeminiClient, GeminiCompletionError


def create_app() -> FastAPI:
    application = FastAPI(
        title="VyomlogicAI Underwriting API",
        version=__version__,
    )

    @application.get("/")
    def root() -> dict[str, object]:
        return {
            "service": "VyomlogicAI Underwriting API",
            "version": __version__,
            "docs": "/docs",
            "endpoints": {
                "health": "/health",
                "ready": "/ready",
            },
        }

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @application.get("/ready")
    def ready() -> JSONResponse:
        settings = get_settings()
        try:
            ping = GeminiClient(settings=settings).ping()
        except GeminiCompletionError as exc:
            raise HTTPException(
                status_code=503,
                detail={"status": "not_ready", "reason": str(exc)},
            ) from exc
        return JSONResponse(
            {
                "status": "ready",
                "vertex": True,
                "flash_model": ping["model"],
                "project": ping["project"],
                "location": ping["location"],
            }
        )

    return application


app = create_app()
