"""The complete SurgiAlert backend: Phase 5 predictions plus Phase 8 storage.

    uvicorn backend.server:create_server --factory
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend import auth
from backend.db import make_sessions
from backend.main import FRONTEND_ORIGINS, create_app
from backend.records import close_interrupted_runs
from backend.routes import router
from rag import config as rag_config
from rag import corpus
from rag.ollama import Ollama
from rag.store import VectorStore

PROTECTED = ("/api/v1/predict", "/api/v1/model-info")  # open in Phase 5


def search_tools(use_llm: bool):
    """Return (store, llm, approved ids). The store is None if there is no index."""
    ollama = Ollama()
    try:
        store = VectorStore(rag_config.INDEX_DIR, ollama)
        ids = set(corpus.approved(corpus.read_sources())["pmcid"])
    except (FileNotFoundError, ValueError):
        store, ids = None, set()
    return store, ollama if use_llm else None, ids


def create_server(model_dir: Path | None = None, database_url: str | None = None,
                  search_factory=search_tools) -> FastAPI:
    app = create_app(model_dir)
    app.title, app.version = "SurgiAlert API", "0.8.0"
    app.state.sessions = make_sessions(database_url)
    app.state.guard = auth.LoginGuard()
    app.state.search_factory = search_factory
    close_interrupted_runs(app.state.sessions)
    app.include_router(router)

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        if request.url.path.rstrip("/") in PROTECTED and request.method != "OPTIONS":
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            with request.app.state.sessions() as session:
                allowed = scheme.lower() == "bearer" and auth.user_for_token(session, token)
            if not allowed:
                return JSONResponse({"detail": "Log in first."}, status_code=401)
        return await call_next(request)

    # Added last so that it also covers the "Log in first" answers above.
    app.add_middleware(
        CORSMiddleware, allow_origins=FRONTEND_ORIGINS,
        allow_methods=["GET", "POST"], allow_headers=["*"])
    return app