from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, Field

from studio.training.config import TrainConfig


class DatasetIn(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    kind: str = Field(pattern="^(sft|preference|classification)$")
    content: str = Field(min_length=2, max_length=20_000_000)  # JSONL text


class DatasetOut(BaseModel):
    id: int
    name: str
    kind: str
    n_rows: int
    report: dict
    created_at: dt.datetime


class RunIn(BaseModel):
    name: str = Field(default="", max_length=160)
    dataset_id: int
    config: TrainConfig


class RunOut(BaseModel):
    id: int
    name: str
    task: str
    config: dict
    dataset_id: int | None
    status: str
    step: int
    total_steps: int
    params: dict
    evaluation: dict
    artifact_dir: str
    error: str
    created_at: dt.datetime
    started_at: dt.datetime | None
    finished_at: dt.datetime | None


class RegisterIn(BaseModel):
    name: str = Field(default="", max_length=120)


class StageIn(BaseModel):
    stage: str = Field(pattern="^(candidate|staging|production|archived)$")


class HubIn(BaseModel):
    repo_id: str = Field(min_length=3, max_length=200, pattern=r"^[\w.-]+/[\w.-]+$")
    private: bool = True
    dry_run: bool = True


class GateTestIn(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class ModelOut(BaseModel):
    id: int
    name: str
    version: int
    run_id: int | None
    stage: str
    path: str
    card: str
    hub_url: str
    created_at: dt.datetime
    evaluation: dict[str, Any] = Field(default_factory=dict)
