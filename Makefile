PY := .venv/bin/python

.PHONY: install lint typecheck test eval demo-offline run ci

install:
	uv venv --python 3.12 .venv
	uv pip install -p $(PY) -e ".[dev]"

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

typecheck:
	.venv/bin/mypy

test:
	.venv/bin/pytest -q

eval:
	$(PY) -m agentdesk.evals.runner

demo-offline:
	LLM_PROVIDER=fake $(PY) -m agentdesk.demo

run:
	.venv/bin/uvicorn agentdesk.api.app:app_factory --factory --reload

ci: lint typecheck test
