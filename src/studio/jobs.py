"""Launching and supervising training jobs as separate processes."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from sqlalchemy.orm import sessionmaker

from studio.config import Settings
from studio.db import RunRow

log = logging.getLogger(__name__)
TERMINAL = ("completed", "failed", "cancelled")


def subprocess_launcher(settings: Settings) -> Callable[[int], int]:
    """Run ``python -m studio.training.run`` with the same database and artifact directory."""

    def launch(run_id: int) -> int:
        env = {**os.environ, "DATABASE_URL": settings.database_url, "RUNS_DIR": str(settings.runs_dir),
               "TOKENIZERS_PARALLELISM": "false"}  # fmt: skip
        exe = settings.python_executable or sys.executable
        log_path = settings.runs_dir / f"run-{run_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb") as fh:
            proc = subprocess.Popen([exe, "-m", "studio.training.run", "--run-id", str(run_id)],
                                    stdout=fh, stderr=subprocess.STDOUT, env=env)  # fmt: skip
            with_pid = proc.pid
            _LIVE[run_id] = proc
            log.info("run %s started (pid %s)", run_id, with_pid)
            try:
                return proc.wait()
            finally:
                _LIVE.pop(run_id, None)

    return launch


_LIVE: dict[int, subprocess.Popen] = {}


class JobManager:
    def __init__(
        self,
        settings: Settings,
        sessions: sessionmaker,
        launcher: Callable[[int], int] | None = None,
    ):
        self.sessions = sessions
        self.launcher = launcher or subprocess_launcher(settings)
        self._pool = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs, thread_name_prefix="train"
        )

    def submit(self, run_id: int) -> None:
        self._pool.submit(self._supervise, run_id)

    def _supervise(self, run_id: int) -> None:
        with self.sessions() as db:
            run = db.get(RunRow, run_id)
            if run is None or run.status in TERMINAL:  # cancelled while queued
                return
        try:
            code = self.launcher(run_id)
        except Exception as exc:
            code, err = -1, f"Could not start the training process: {exc}"
        else:
            err = f"The training process exited with code {code} without reporting a result."
        with (
            self.sessions() as db
        ):  # a crashed process (OOM kill, segfault) cannot report its own failure
            run = db.get(RunRow, run_id)
            if run.status not in TERMINAL:
                run.status = "cancelled" if run.status == "cancelling" else "failed"
                run.error = "" if run.status == "cancelled" else err
                run.finished_at = datetime.now(UTC)
                db.commit()

    @staticmethod
    def terminate(run_id: int) -> bool:
        proc = _LIVE.get(run_id)
        if proc and proc.poll() is None:
            proc.terminate()
            return True
        return False
