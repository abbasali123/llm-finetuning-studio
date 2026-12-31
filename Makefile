.PHONY: install test test-fast lint run web seed train-smoke up

install:
	uv venv --python 3.12 && uv pip install -e ".[dev,train]" && cd frontend && npm ci
test:
	.venv/bin/pytest -q && cd frontend && npm test
test-fast:  ## skip the tiny-model training integration tests
	.venv/bin/pytest -q -m "not train"
lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check . && cd frontend && npm run typecheck
run:
	.venv/bin/studio serve
web:
	cd frontend && npm run dev
seed:
	.venv/bin/studio seed
train-smoke:  ## a CPU run on a tiny random GPT-2 (dataset 1 = the sample SFT set after `make seed`)
	.venv/bin/studio train configs/smoke-sft.yaml --dataset 1
up:
	docker compose up --build
