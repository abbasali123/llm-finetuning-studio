"""Experiment tracking: metrics go to the database (and a JSONL file), and optionally to MLflow."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from studio.db import MetricRow, RunRow

log = logging.getLogger(__name__)


class Tracker:
    def __init__(
        self, sessions: sessionmaker, run_id: int, artifact_dir: Path, mlflow_uri: str | None = None
    ):
        self.sessions, self.run_id, self.dir = sessions, run_id, artifact_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._jsonl = (self.dir / "metrics.jsonl").open("a")
        self._mlflow = None
        if mlflow_uri:
            try:
                import mlflow

                mlflow.set_tracking_uri(mlflow_uri)
                mlflow.set_experiment("llm-finetuning-studio")
                mlflow.start_run(run_name=f"run-{run_id}")
                self._mlflow = mlflow
            except ImportError:
                log.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed; skipping.")

    def log(self, step: int, **metrics: float) -> None:
        clean = {k: float(v) for k, v in metrics.items() if v is not None}
        with self.sessions() as db:
            db.add_all(
                MetricRow(run_id=self.run_id, step=step, name=k, value=v) for k, v in clean.items()
            )
            run = db.get(RunRow, self.run_id)
            run.step = max(run.step, step)
            db.commit()
        self._jsonl.write(json.dumps({"step": step, **clean}) + "\n")
        self._jsonl.flush()
        if self._mlflow:
            self._mlflow.log_metrics(clean, step=step)

    def set(self, **fields) -> None:
        with self.sessions() as db:
            run = db.get(RunRow, self.run_id)
            for k, v in fields.items():
                setattr(run, k, v)
            db.commit()

    def params(self, params: dict) -> None:
        self.set(params=params)
        if self._mlflow:
            self._mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def should_stop(self) -> bool:
        with self.sessions() as db:
            return bool(db.get(RunRow, self.run_id).status == "cancelling")

    def finish(self, status: str, error: str = "") -> None:
        self.set(status=status, error=error[:2000], finished_at=datetime.now(UTC))
        self._jsonl.close()
        if self._mlflow:
            self._mlflow.end_run()
