"""Application service: datasets, training runs, the model registry."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from studio import schemas as S
from studio.config import Settings
from studio.data import validate
from studio.db import DatasetRow, MetricRow, ModelRow, RunRow
from studio.errors import ConflictError, NotFoundError, StudioError, ValidationError
from studio.hub import push_to_hub
from studio.jobs import TERMINAL, JobManager

SAMPLES = Path(__file__).parent / "data" / "samples"
SAMPLE_META = {
    "sft": ("Support Q&A (SFT sample)", "sft"),
    "preference": ("Concise vs vague answers (DPO sample)", "preference"),
    "classification": ("Attack vs benign prompts (classifier sample)", "classification"),
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "model"


class Service:
    def __init__(self, settings: Settings, sessions: sessionmaker, jobs: JobManager | None = None):
        self.s, self.sessions = settings, sessions
        self.jobs = jobs or JobManager(settings, sessions)
        self._lock = threading.Lock()

    # ------------------------------------------------------------ datasets
    def create_dataset(self, body: S.DatasetIn) -> DatasetRow:
        report, rows = validate(body.kind, body.content)
        if not rows:
            raise ValidationError(
                "No valid rows. "
                + (report.errors[0]["message"] if report.errors else "The file is empty.")
            )
        with self.sessions() as db:
            row = DatasetRow(
                name=body.name, kind=body.kind, path="", n_rows=len(rows), report=report.to_dict()
            )
            db.add(row)
            try:
                db.flush()
            except IntegrityError as exc:
                raise ConflictError(f"A dataset named '{body.name}' already exists.") from exc
            path = Path(self.s.uploads_dir) / f"{row.id}-{_slug(body.name)}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n"
            )  # only valid, de-duplicated rows
            row.path = str(path)
            db.commit()
            return row

    def list_datasets(self) -> list[DatasetRow]:
        with self.sessions() as db:
            return list(db.scalars(select(DatasetRow).order_by(DatasetRow.id)))

    def get_dataset(self, did: int, preview: int = 5) -> dict:
        with self.sessions() as db:
            row = db.get(DatasetRow, did)
            if row is None:
                raise NotFoundError("Dataset not found.")
            lines = Path(row.path).read_text().splitlines()[:preview]
            return {"id": row.id, "name": row.name, "kind": row.kind, "n_rows": row.n_rows, "report": row.report,
                    "created_at": row.created_at, "preview": [json.loads(x) for x in lines]}  # fmt: skip

    def delete_dataset(self, did: int) -> None:
        with self.sessions() as db:
            row = db.get(DatasetRow, did)
            if row is None:
                raise NotFoundError("Dataset not found.")
            Path(row.path).unlink(missing_ok=True)
            db.delete(row)
            db.commit()

    # ------------------------------------------------------------ runs
    def create_run(self, body: S.RunIn) -> RunRow:
        with self.sessions() as db:
            ds = db.get(DatasetRow, body.dataset_id)
            if ds is None:
                raise NotFoundError(f"Dataset {body.dataset_id} not found.")
            if ds.kind != body.config.dataset_kind:
                raise ValidationError(
                    f"A '{body.config.task}' run needs a '{body.config.dataset_kind}' dataset; '{ds.name}' is '{ds.kind}'."
                )
            row = RunRow(name=body.name or f"{body.config.task} on {ds.name}", task=body.config.task,
                         config=body.config.model_dump(), dataset_id=ds.id)  # fmt: skip
            db.add(row)
            db.commit()
        self.jobs.submit(row.id)
        return row

    def list_runs(self, task: str | None = None, limit: int = 100) -> list[RunRow]:
        with self.sessions() as db:
            q = select(RunRow).order_by(RunRow.id.desc()).limit(min(limit, 500))
            if task:
                q = q.where(RunRow.task == task)
            return list(db.scalars(q))

    def get_run(self, rid: int) -> RunRow:
        with self.sessions() as db:
            row = db.get(RunRow, rid)
            if row is None:
                raise NotFoundError("Run not found.")
            return row

    def metrics(self, rid: int) -> dict[str, list[list[float]]]:
        self.get_run(rid)
        out: dict[str, list[list[float]]] = {}
        with self.sessions() as db:
            for m in db.scalars(
                select(MetricRow)
                .where(MetricRow.run_id == rid)
                .order_by(MetricRow.step, MetricRow.id)
            ):
                out.setdefault(m.name, []).append([m.step, m.value])
        return out

    def cancel(self, rid: int) -> RunRow:
        with self.sessions() as db:
            row = db.get(RunRow, rid)
            if row is None:
                raise NotFoundError("Run not found.")
            if row.status == "queued":
                row.status, row.finished_at = "cancelled", datetime.now(UTC)
            elif row.status == "running":
                row.status = "cancelling"
            db.commit()
        if row.status == "cancelling":
            threading.Timer(
                20.0, JobManager.terminate, args=(rid,)
            ).start()  # a stuck job must not live forever
        return row

    def log_tail(self, rid: int, lines: int = 80) -> str:
        self.get_run(rid)
        p = Path(self.s.runs_dir) / f"run-{rid}.log"
        return "\n".join(p.read_text(errors="replace").splitlines()[-lines:]) if p.exists() else ""

    def compare(self, ids: list[int]) -> dict:
        runs = [self.get_run(i) for i in ids]
        metrics = sorted({k for r in runs for k in r.evaluation.get("after", {})})
        return {
            "runs": [{"id": r.id, "name": r.name, "task": r.task, "status": r.status} for r in runs],
            "metrics": {m: [{"run": r.id, "before": r.evaluation.get("before", {}).get(m), "after": r.evaluation.get("after", {}).get(m)} for r in runs] for m in metrics},
        }  # fmt: skip

    # ------------------------------------------------------------ registry
    def register(self, rid: int, name: str = "") -> ModelRow:
        run = self.get_run(rid)
        if run.status != "completed":
            raise ValidationError("Only completed runs can be registered.")
        art = Path(run.artifact_dir)
        sub = next(
            (p for p in ("model.json", "merged", "adapter", "model") if (art / p).exists()), None
        )
        if sub is None:
            raise StudioError("This run produced no model files.")
        with self.sessions() as db:
            n = name or _slug(run.name)
            version = (
                db.scalar(select(func.max(ModelRow.version)).where(ModelRow.name == n)) or 0
            ) + 1
            card = (art / "README.md").read_text() if (art / "README.md").exists() else ""
            row = ModelRow(name=n, version=version, run_id=rid, path=str(art / sub), card=card)
            db.add(row)
            db.commit()
            return row

    def model_out(self, m: ModelRow) -> dict:
        ev = {}
        if m.run_id:
            with contextlib.suppress(NotFoundError):
                ev = self.get_run(m.run_id).evaluation
        return {"id": m.id, "name": m.name, "version": m.version, "run_id": m.run_id, "stage": m.stage, "path": m.path,
                "card": m.card, "hub_url": m.hub_url, "created_at": m.created_at, "evaluation": ev}  # fmt: skip

    def list_models(self) -> list[ModelRow]:
        with self.sessions() as db:
            return list(
                db.scalars(select(ModelRow).order_by(ModelRow.name, ModelRow.version.desc()))
            )

    def _model(self, mid: int) -> ModelRow:
        with self.sessions() as db:
            m = db.get(ModelRow, mid)
            if m is None:
                raise NotFoundError("Model not found.")
            return m

    def set_stage(self, mid: int, stage: str) -> ModelRow:
        with self.sessions() as db:
            m = db.get(ModelRow, mid)
            if m is None:
                raise NotFoundError("Model not found.")
            if stage == "production":  # one production version per model name
                for other in db.scalars(
                    select(ModelRow).where(ModelRow.name == m.name, ModelRow.stage == "production")
                ):
                    other.stage = "archived"
            m.stage = stage
            db.commit()
            return m

    def push(self, mid: int, body: S.HubIn) -> dict:
        m = self._model(mid)
        token = self.s.hf_token.get_secret_value() if self.s.hf_token else None
        out = push_to_hub(m.path, body.repo_id, token, body.private, body.dry_run)
        if out["uploaded"]:
            with self.sessions() as db:
                db.get(ModelRow, mid).hub_url = out["url"]
                db.commit()
        return out

    def gate_test(self, mid: int, text: str) -> dict:
        from studio.training.classifier import GateEngine

        m = self._model(mid)
        path = Path(m.path)
        if path.name != "model.json":
            raise ValidationError(
                "Only exported sklearn classifiers can be tried here; load transformer models with PEFT."
            )
        return GateEngine.load(path).check(text)

    def export_gate(self, mid: int, dest: str) -> str:
        m = self._model(mid)
        if Path(m.path).name != "model.json":
            raise ValidationError(
                "Only exported sklearn classifiers can be exported as a gate engine."
            )
        shutil.copy(m.path, dest)
        return dest

    # ------------------------------------------------------------ seeding
    def seed(self) -> int:
        made = 0
        with self.sessions() as db:
            have = set(db.scalars(select(DatasetRow.name)))
        for stem, (name, kind) in SAMPLE_META.items():
            if name not in have:
                self.create_dataset(
                    S.DatasetIn(
                        name=name, kind=kind, content=(SAMPLES / f"{stem}.jsonl").read_text()
                    )
                )
                made += 1
        return made

    def active_runs(self) -> int:
        with self.sessions() as db:
            return (
                db.scalar(
                    select(func.count()).select_from(RunRow).where(RunRow.status.notin_(TERMINAL))
                )
                or 0
            )
