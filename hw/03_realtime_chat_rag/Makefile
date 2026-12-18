.RECIPEPREFIX := >
.DEFAULT_GOAL := help

PY = uv run --locked python
SERVE = uv run --locked uvicorn

.PHONY: help setup infra init domain chat test check dev eval grade verify load mock concurrency stop

help:
>@echo setup infra init domain chat test check dev eval grade verify load mock concurrency stop

setup:
>uv sync --locked --python 3.12

.env: | setup
>$(PY) -c "from secrets import token_hex; from pathlib import Path; p=Path('.env.example'); s=p.read_text(encoding='utf-8-sig'); f=open('.env','x',encoding='utf-8'); f.write(''.join(line+token_hex(24)+'\n' if line.endswith('=') else line+'\n' for line in s.splitlines())); f.close()"

infra: .env
>docker compose up -d --wait postgres
>docker compose up -d vllm

init: setup infra
>docker compose exec -T postgres psql -U nimbus -d nimbusdesk -v ON_ERROR_STOP=1 -1 -f /docker-entrypoint-initdb.d/01-schema.sql
>$(PY) -m tools.validate_data
>$(PY) -m nimbus.seed
>$(PY) -m nimbus.agent.retrieval

domain:
>$(SERVE) nimbus.api.domain:app --host 127.0.0.1 --port 8002

chat:
>$(SERVE) nimbus.api.chat:app --host 127.0.0.1 --port 8000

test:
>$(PY) -m unittest tools.test_agent
>$(PY) -m tools.check_regression

check:
>$(PY) -m tools.run_eval --check

dev:
>$(PY) -m tools.run_eval --dev

eval:
>$(PY) -m tools.run_eval --eval

grade:
>$(PY) -m tools.run_eval --grade

verify:
>$(PY) -m tools.metrics

load:
>$(PY) -m tools.run_load candidate

mock:
>$(SERVE) tools.check_concurrency:make_test_app --factory --host 127.0.0.1 --port 8003

concurrency:
>$(PY) -m tools.check_concurrency

stop:
>docker compose stop
