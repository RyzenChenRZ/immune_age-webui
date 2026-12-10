from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.artifacts import ArtifactBundle, load_bundle
from app.core.predictor import Predictor
from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def bundle() -> ArtifactBundle:
    return load_bundle(Path("artifacts"))


@pytest.fixture(scope="session")
def predictor(bundle: ArtifactBundle) -> Predictor:
    return Predictor(bundle)


@pytest.fixture(scope="session")
def demo_features(bundle: ArtifactBundle) -> dict[str, float]:
    return dict(bundle.metadata["demo"]["input"])
