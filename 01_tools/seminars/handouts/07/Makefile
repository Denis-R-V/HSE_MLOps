.DEFAULT_GOAL := help
.PHONY: help setup lint format test repro dag metrics push clean check

help:  ## показать список целей
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-10s\033[0m %s\n",$$1,$$2}'

setup:  ## окружение по локу + git-хуки
	uv sync --all-groups --locked && uv run --locked pre-commit install --install-hooks
lint:  ## проверить код
	uv run --locked ruff check src tests && uv run --locked ruff format --check src tests
format:  ## отформатировать
	uv run --locked ruff check --fix src tests && uv run --locked ruff format src tests
test:  ## тесты
	uv run --locked pytest
repro:  ## пересчитать пайплайн
	uv run --locked dvc repro
dag:  ## граф стадий
	uv run --locked dvc dag
metrics:  ## метрики
	uv run --locked dvc metrics show
push:  ## артефакты в хранилище
	uv run --locked dvc push
clean:  ## убрать мусор
	rm -rf .pytest_cache .ruff_cache outputs multirun
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

check: lint test  ## то же, что гоняет CI
