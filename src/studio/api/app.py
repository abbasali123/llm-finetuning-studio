from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from studio import __version__
from studio import schemas as S
from studio.config import Settings, get_settings
from studio.errors import ConflictError, NotFoundError, StudioError, TrainingError, ValidationError
from studio.factory import build_service
from studio.service import Service


def create_app(settings: Settings | None = None, service: Service | None = None) -> FastAPI:
    s = settings or get_settings()
    logging.basicConfig(level=s.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.svc = service or build_service(s)
        app.state.svc.seed()
        yield

    app = FastAPI(title="LLM Fine-Tuning Studio", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in s.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(StudioError)
    async def _errors(_: Request, exc: StudioError):
        code = {
            NotFoundError: 404,
            ConflictError: 409,
            ValidationError: 422,
            TrainingError: 400,
        }.get(type(exc), 400)
        return JSONResponse({"detail": str(exc)}, status_code=code)

    def svc(request: Request) -> Service:
        return request.app.state.svc

    def auth(x_api_key: str | None = Header(default=None)) -> None:
        if s.api_key is None:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, s.api_key.get_secret_value()):
            raise HTTPException(401, "Missing or invalid API key.")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__}

    api = APIRouter(prefix="/api", dependencies=[Depends(auth)])

    @api.get("/config")
    def config(sv: Service = Depends(svc)):
        return {"version": __version__, "auth_required": s.api_key is not None, "hub_enabled": s.hf_token is not None,
                "mlflow": bool(s.mlflow_tracking_uri), "max_concurrent_jobs": s.max_concurrent_jobs,
                "tasks": ["sft", "dpo", "distill", "classifier"]}  # fmt: skip

    @api.get("/datasets", response_model=list[S.DatasetOut])
    def datasets(sv: Service = Depends(svc)):
        return [S.DatasetOut.model_validate(d, from_attributes=True) for d in sv.list_datasets()]

    @api.post("/datasets", response_model=S.DatasetOut, status_code=201)
    def add_dataset(body: S.DatasetIn, sv: Service = Depends(svc)):
        return S.DatasetOut.model_validate(sv.create_dataset(body), from_attributes=True)

    @api.get("/datasets/{did}")
    def dataset(did: int, sv: Service = Depends(svc)):
        return sv.get_dataset(did)

    @api.delete("/datasets/{did}", status_code=204)
    def del_dataset(did: int, sv: Service = Depends(svc)):
        sv.delete_dataset(did)

    @api.post("/runs", response_model=S.RunOut, status_code=202)
    def start_run(body: S.RunIn, sv: Service = Depends(svc)):
        return S.RunOut.model_validate(sv.create_run(body), from_attributes=True)

    @api.get("/runs", response_model=list[S.RunOut])
    def runs(task: str | None = None, limit: int = 100, sv: Service = Depends(svc)):
        return [S.RunOut.model_validate(r, from_attributes=True) for r in sv.list_runs(task, limit)]

    @api.get("/runs/compare")
    def compare(ids: list[int] = Query(...), sv: Service = Depends(svc)):
        return sv.compare(ids)

    @api.get("/runs/{rid}", response_model=S.RunOut)
    def get_run(rid: int, sv: Service = Depends(svc)):
        return S.RunOut.model_validate(sv.get_run(rid), from_attributes=True)

    @api.get("/runs/{rid}/metrics")
    def metrics(rid: int, sv: Service = Depends(svc)):
        return sv.metrics(rid)

    @api.get("/runs/{rid}/log", response_class=PlainTextResponse)
    def log_tail(rid: int, sv: Service = Depends(svc)):
        return sv.log_tail(rid)

    @api.post("/runs/{rid}/cancel", response_model=S.RunOut)
    def cancel(rid: int, sv: Service = Depends(svc)):
        return S.RunOut.model_validate(sv.cancel(rid), from_attributes=True)

    @api.post("/runs/{rid}/register", response_model=S.ModelOut, status_code=201)
    def register(rid: int, body: S.RegisterIn, sv: Service = Depends(svc)):
        return sv.model_out(sv.register(rid, body.name))

    @api.get("/models", response_model=list[S.ModelOut])
    def models(sv: Service = Depends(svc)):
        return [sv.model_out(m) for m in sv.list_models()]

    @api.post("/models/{mid}/stage", response_model=S.ModelOut)
    def stage(mid: int, body: S.StageIn, sv: Service = Depends(svc)):
        return sv.model_out(sv.set_stage(mid, body.stage))

    @api.post("/models/{mid}/push")
    def push(mid: int, body: S.HubIn, sv: Service = Depends(svc)):
        return sv.push(mid, body)

    @api.post("/models/{mid}/try")
    def try_model(mid: int, body: S.GateTestIn, sv: Service = Depends(svc)):
        return sv.gate_test(mid, body.text)

    app.include_router(api)
    return app


def app() -> FastAPI:
    """ASGI factory for ``uvicorn --factory``."""
    return create_app()
