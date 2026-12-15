# Immune Age Estimation

[![CI](https://github.com/RyzenChenRZ/immune_age-webui/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RyzenChenRZ/immune_age-webui/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11--3.12-blue)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-2.2.0-blue)](https://github.com/RyzenChenRZ/immune_age-webui/releases)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A web application and JSON API that estimates a research-grade immune age from peripheral blood immune markers.

> **For research and wellness assessment only. Not a diagnosis or treatment recommendation.**
> Not intended for diagnostic, treatment, prognostic, insurance, or employment decisions.

## Overview

The application uses Gaussian process regression to estimate chronological age from 11 peripheral blood immune markers, together with 80% and 90% conformal reference intervals. An optional chronological-age input is used only to compute immune-age acceleration and is never fed to the model.

Every prediction also returns exact Shapley contributions that satisfy:

```text
baseline + sum of feature contributions = prediction
```

The home page provides a calculator. Model details, methodology, FAQ, and limitations live on `/model-card`.

## Features

- Immune age, 80%/90% reference intervals, and immune-age acceleration
- Exact Shapley contributions per marker, without sampling approximations
- Out-of-distribution (OOD), extrapolation, and reliability flags
- Bilingual (Chinese/English) web interface
- FastAPI JSON API
- Docker deployment configuration, GitHub Actions CI, and pytest suite

## Quick Start

Requires Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/RyzenChenRZ/immune_age-webui.git
cd immune_age-webui
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

Model artifacts are included in `artifacts/`; training data is not needed to run the application.

<details>
<summary>Install with pip instead</summary>

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

</details>

## Usage

### Web

| Page | Description |
| --- | --- |
| `/` | Enter measurements and view the prediction, intervals, and per-marker contributions |
| `/model-card` | Model card, methodology, FAQ, and scope of use |

### API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/meta` | Feature definitions, training distributions, metrics, and example input |
| `POST` | `/api/v1/predict` | Immune age, intervals, Shapley contributions, OOD, and reliability |
| `GET` | `/healthz` | Liveness check |
| `GET` | `/readyz` | Model readiness check |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/demo_request.json
```

See [docs/API.md](docs/API.md) for the full request and response contract.

## Model

- Input: 11 peripheral blood immune markers; units and percentage parent gates must match the original lab report
- Preprocessing: `StandardScaler`
- Model: `GaussianProcessRegressor` (RBF kernel with white noise)
- Explanations: exact Shapley values, using the training-cohort median as baseline
- Intervals: symmetric conformal intervals calibrated with finite-sample quantiles
- Output: predicted age, 80%/90% intervals, Shapley contributions, OOD and reliability flags

### Validation Summary

| Item | Result |
| --- | ---: |
| Cohort | 125 healthy adults, ages 21–66, single-centre cross-sectional |
| Features | 11 (41 candidates) |
| Internal repeated-CV MAE | 5.52 years |
| Internal repeated-CV R² | 0.475 |
| Subject-level MAE | 5.45 years |

These metrics are internal cross-validation results, not independent external validation. The model has no external, prospective, or multi-centre validation, and the internal metrics should not be read as a guarantee of clinical performance.

## Deployment

### Docker

```bash
docker compose up -d --build
curl -f http://127.0.0.1:8000/readyz
```

The image is built in multiple stages, runs as a non-root user with a read-only root filesystem, and includes a health check.

### Direct Run

```bash
APP_ENV=production uv run --no-dev uvicorn app.main:app \
  --host 0.0.0.0 --port 8000
```

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for environment variables and reverse-proxy configuration.

## Development and Reproduction

Training data is not distributed with this repository. Reproducing training requires controlled local raw data.

```bash
uv run python -m scripts.make_deidentified_data
make audit
make adopt
make train
```

`make audit-minimal` and `make audit-full` provide lighter and more complete feature-selection audits, respectively. The workflow uses fixed random seeds and does not tune against the test set.

### Tests

```bash
uv run pytest -q
uv run ruff check .
```

## Documentation

| Topic | Document |
| --- | --- |
| Model card, metrics, and limitations | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| Validation protocol | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| Feature-selection audit | [docs/FEATURE_SELECTION.md](docs/FEATURE_SELECTION.md) |
| Data dictionary | [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) |
| API contract | [docs/API.md](docs/API.md) |
| Deployment guide | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |

## Project Structure

```text
app/        FastAPI application, Jinja templates, and static assets
training/   feature definitions, model training, calibration, explanations, and OOD
artifacts/  verified model files and aggregate audit outputs
docs/       model card, protocol, data dictionary, API, and deployment docs
tests/      pytest tests
scripts/    de-identification, smoke test, and production startup
data/       local data directory (cohort data is never committed)
```

## Scope and Limitations

- Single-centre, cross-sectional cohort of healthy adults; no independent external validation
- Valid for ages 21–66; values outside this range are extrapolation
- OOD checks cannot cover every possible distribution shift
- Percentage markers must use the same parent gates as in training
- The application does not persist inputs or log form values or predictions
- De-identification is not anonymization; age combined with rare marker patterns may still allow indirect identification
- Not intended for diagnosis, treatment, prognosis, insurance, or employment decisions

## License

[MIT](LICENSE)
