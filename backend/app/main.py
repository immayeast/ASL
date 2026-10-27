"""FastAPI application entry point: ``uvicorn app.main:app`` from backend/."""
from __future__ import annotations

import json
import logging
import time

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .config import BACKEND_DIR, REPO_DIR, Settings, get_settings
from .services.interpretation import Conflict, InterpretationService, NotFound
from .vision.media import MediaValidationError
from .vision.training import TrainingError


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)), "level": record.levelname,
             "logger": record.name, "msg": record.getMessage()}
        for k in ("session_id", "seq", "phase", "kind", "title"):
            if hasattr(record, k):
                d[k] = getattr(record, k)
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d)


def configure_logging() -> None:
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [h]
    root.setLevel(logging.INFO)


def create_app(settings: Settings | None = None, service: InterpretationService | None = None) -> FastAPI:
    load_dotenv(REPO_DIR / ".env")
    load_dotenv(BACKEND_DIR / ".env")
    settings = settings or get_settings()
    app = FastAPI(title="ASL Conversation Agent API", version="0.1.0")
    app.state.service = service or InterpretationService(settings)
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                       allow_origin_regex=settings.cors_origin_regex or None,
                       allow_methods=["*"], allow_headers=["*"])

    def err(status: int, code: str, message: str):
        return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})

    @app.exception_handler(NotFound)
    async def _nf(_: Request, e: NotFound):
        return err(404, "not_found", f"Session {e} not found.")

    @app.exception_handler(Conflict)
    async def _cf(_: Request, e: Conflict):
        return err(409, "conflict", str(e))

    @app.exception_handler(MediaValidationError)
    async def _mv(_: Request, e: MediaValidationError):
        return err(422, e.code, e.message)

    @app.exception_handler(TrainingError)
    async def _te(_: Request, e: TrainingError):
        return err(422, "training_error", str(e))

    app.include_router(router)
    if settings.static_dir and (settings.static_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="frontend")  # after /api
    return app


configure_logging()
app = create_app()
