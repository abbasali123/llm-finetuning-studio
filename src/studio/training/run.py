"""Training job entry point: ``python -m studio.training.run --run-id N``.

Runs as its own process so a long GPU job never blocks the API and can be cancelled or can crash
without taking the server down. All state goes through the database.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import traceback
from datetime import UTC, datetime
from pathlib import Path

from studio.config import Settings, get_settings
from studio.data import split, validate
from studio.db import DatasetRow, RunRow, make_engine, make_session_factory
from studio.errors import TrainingError
from studio.modelcard import render_card
from studio.training.config import TrainConfig
from studio.training.tracker import Tracker

log = logging.getLogger("studio.train")


def execute(run_id: int, settings: Settings | None = None) -> str:
    """Run one job to completion. Returns the final status."""
    s = settings or get_settings()
    sessions = make_session_factory(make_engine(s.database_url))
    with sessions() as db:
        run = db.get(RunRow, run_id)
        cfg = TrainConfig(**run.config)
        ds = db.get(DatasetRow, run.dataset_id) if run.dataset_id else None
        ds_info = (
            {"name": ds.name, "kind": ds.kind, "n_rows": ds.n_rows, "path": ds.path} if ds else None
        )
        name = run.name
    art = Path(s.runs_dir) / f"run-{run_id}"
    tracker = Tracker(sessions, run_id, art, s.mlflow_tracking_uri)
    tracker.set(
        status="running", started_at=datetime.now(UTC), pid=os.getpid(), artifact_dir=str(art)
    )
    try:
        if ds_info is None:
            raise TrainingError("This run has no dataset.")
        if ds_info["kind"] != cfg.dataset_kind:
            raise TrainingError(
                f"A '{cfg.task}' run needs a '{cfg.dataset_kind}' dataset, but this one is '{ds_info['kind']}'."
            )
        report, rows = validate(ds_info["kind"], Path(ds_info["path"]).read_text())
        if not report.ok and report.n_valid == 0:
            raise TrainingError("The dataset has no valid rows.")
        train_rows, val_rows = split(rows, cfg.val_fraction, cfg.seed)
        (art / "config.json").write_text(cfg.model_dump_json(indent=2))
        if cfg.task == "classifier" and cfg.classifier_backend == "sklearn":
            from studio.training.trainers import run_sklearn

            outcome = run_sklearn(cfg, train_rows, val_rows, tracker, art)
        else:
            from studio.training.trainers import run_torch

            outcome = run_torch(cfg, train_rows, val_rows, tracker, art)
        tracker.set(evaluation=outcome["evaluation"], params=outcome["params"])
        card = render_card(
            name, cfg.task, cfg.model_dump(), outcome["params"], outcome["evaluation"], ds_info
        )
        (art / "README.md").write_text(card)
        (art / "eval.json").write_text(json.dumps(outcome["evaluation"], indent=2))
        status = "cancelled" if outcome.get("stopped") else "completed"
        tracker.finish(status)
        return status
    except Exception as exc:
        log.error("run %s failed:\n%s", run_id, traceback.format_exc())
        msg = str(exc) if isinstance(exc, TrainingError) else f"{type(exc).__name__}: {exc}"
        tracker.finish("failed", msg)
        return "failed"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("studio.training.run")
    p.add_argument("--run-id", type=int, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level="INFO")
    return 0 if execute(a.run_id) in ("completed", "cancelled") else 1


if __name__ == "__main__":
    raise SystemExit(main())
