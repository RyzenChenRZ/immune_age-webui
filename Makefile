.PHONY: install deidentify audit train test lint run prod smoke docker

install:
	uv sync

deidentify:
	uv run python -m scripts.make_deidentified_data

audit:
	uv run python -m training.select_features

train:
	uv run python -m training.train

test:
	uv run pytest

lint:
	uv run ruff check .

run:
	uv run uvicorn app.main:app --reload --port 8000

prod:
	./scripts/run_prod.sh

smoke:
	uv run python scripts/smoke.py

docker:
	docker compose up -d --build
