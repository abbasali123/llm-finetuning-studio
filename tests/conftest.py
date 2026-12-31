import time
from pathlib import Path

import pytest

from studio.config import Settings
from studio.db import Base, make_engine, make_session_factory
from studio.jobs import JobManager
from studio.service import Service
from studio.training.run import execute

SAMPLES = Path(__file__).parent.parent / "src" / "studio" / "data" / "samples"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, database_url=f"sqlite:///{tmp_path}/t.db",
                    runs_dir=tmp_path / "runs", uploads_dir=tmp_path / "uploads")  # fmt: skip


@pytest.fixture
def service(settings) -> Service:
    """Jobs run in-process (same code path as the subprocess entry point), so tests stay fast."""
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    sessions = make_session_factory(engine)
    jobs = JobManager(
        settings, sessions, launcher=lambda rid: 0 if execute(rid, settings) != "failed" else 1
    )
    svc = Service(settings, sessions, jobs)
    svc.seed()
    return svc


def wait(svc: Service, rid: int, timeout: float = 120.0):
    end = time.time() + timeout
    while time.time() < end:
        row = svc.get_run(rid)
        if row.status in ("completed", "failed", "cancelled"):
            return row
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def dataset_id(svc: Service, kind: str) -> int:
    return next(d.id for d in svc.list_datasets() if d.kind == kind)
