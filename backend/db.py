"""Database connection (SQLite now, PostgreSQL possible later through the URL)."""
from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.models import Base

DEFAULT_URL = "sqlite:///data/app/surgialert.db"  # ignored by git


def database_url() -> str:
    return os.getenv("SURGIALERT_DATABASE_URL", DEFAULT_URL)


def make_sessions(url: str | None = None) -> sessionmaker:
    """Create missing tables and return a session factory."""
    url = url or database_url()
    options = {}
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        options["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, **options)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection, _record):
            connection.execute("PRAGMA foreign_keys=ON")
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)