.PHONY: install deidentify audit audit-full audit-minimal adopt train test lint run prod smoke docker

install:
	uv sync

deidentify:
	uv run python -m scripts.make_deidentified_data

# Practical bounded audit (13 scenarios). Not the maximal full audit.
audit:
	uv run python -m training.select_features --scenario-set core --nested-boot 30 --boot 100

# Maximal 22-scenario audit; requires more compute.
audit-full:
	uv run python -m training.select_features --scenario-set full --nested-boot 100 --boot 300

# Low-compute subset (3 scenarios); skips the optional selection-stage conformal comparison.
audit-minimal:
	uv run python -m training.select_features --scenario-set minimal --nested-boot 10 --boot 30 --skip-conformal

# Method B: adopt the procedure-level recommended panel, refit on all training data.
adopt:
	uv run python -m training.select_features --adopt-procedure --boot 100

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
