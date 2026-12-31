from __future__ import annotations

from studio.config import Settings, get_settings
from studio.db import Base, make_engine, make_session_factory
from studio.service import Service


def build_service(settings: Settings | None = None, create_tables: bool | None = None) -> Service:
    s = settings or get_settings()
    engine = make_engine(s.database_url)
    if s.auto_create_tables if create_tables is None else create_tables:
        Base.metadata.create_all(engine)
    return Service(s, make_session_factory(engine))
