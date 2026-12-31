"""Command line: serve the API, validate datasets and run training jobs headlessly."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from studio import schemas as S
from studio.config import get_settings
from studio.data import validate
from studio.factory import build_service
from studio.training.config import TrainConfig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("studio")
    sub = p.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sub.add_parser("seed")
    v = sub.add_parser("validate", help="validate a JSONL dataset")
    v.add_argument("path")
    v.add_argument("--kind", required=True, choices=["sft", "preference", "classification"])
    t = sub.add_parser("train", help="run a training config (YAML) to completion")
    t.add_argument("config")
    t.add_argument("--dataset", type=int, required=True, help="dataset id")
    t.add_argument("--name", default="")
    a = p.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn

        uvicorn.run("studio.api.app:app", factory=True, host=a.host, port=a.port)
        return 0
    if a.cmd == "validate":
        report, _ = validate(a.kind, Path(a.path).read_text())
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.ok else 1
    svc = build_service(get_settings())
    if a.cmd == "seed":
        print(f"added {svc.seed()} sample dataset(s)")
        return 0
    cfg = TrainConfig(**yaml.safe_load(Path(a.config).read_text()))
    svc.seed()
    run = svc.create_run(S.RunIn(name=a.name, dataset_id=a.dataset, config=cfg))
    while (row := svc.get_run(run.id)).status in ("queued", "running", "cancelling"):
        print(f"\rstep {row.step}/{row.total_steps}", end="", flush=True)
        time.sleep(1)
    print(f"\nrun {row.id}: {row.status} {row.error}")
    print(
        json.dumps(
            {"before": row.evaluation.get("before"), "after": row.evaluation.get("after")}, indent=2
        )
    )
    return 0 if row.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
