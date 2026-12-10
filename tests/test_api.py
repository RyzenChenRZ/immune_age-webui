from __future__ import annotations

import re

from app import __version__


def demo_payload(client):
    meta = client.get("/api/v1/meta").json()
    return {
        "features": meta["demo"]["input"],
        "chronological_age": 50,
        "locale": "zh",
    }


def test_health_and_readiness(client):
    assert client.get("/healthz").status_code == 200
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


def test_meta_contract(client):
    response = client.get("/api/v1/meta")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"]["version"] == __version__
    feature_keys = {feature["key"] for feature in payload["features"]}
    assert 1 <= len(feature_keys) <= 14
    assert feature_keys == set(payload["demo"]["input"])
    assert payload["metrics"]["n_samples"] == 125
    assert payload["conformal"]["coverage_90"] > 0.8
    assert "zh" in payload["disclaimers"] and "en" in payload["disclaimers"]


def test_predict_contract(client):
    payload = demo_payload(client)
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert set(data) >= {"model", "prediction", "acceleration", "contributions", "quality"}
    assert data["prediction"]["interval_80"][0] < data["prediction"]["interval_80"][1]
    assert data["acceleration"]["status"] in {"older", "younger", "consistent"}
    expected_keys = set(payload["features"])
    contributed_keys = {item["key"] for item in data["contributions"]}
    assert len(data["contributions"]) == len(expected_keys)
    assert len(contributed_keys) == len(data["contributions"])
    assert contributed_keys == expected_keys
    assert data["quality"]["reliability"] in {"high", "medium", "low"}


def test_predict_validation_error(client):
    payload = demo_payload(client)
    missing_key = next(iter(payload["features"]))
    payload["features"].pop(missing_key)
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["fields"][0]["key"] == missing_key


def test_predict_hard_range_error(client):
    meta = client.get("/api/v1/meta").json()
    feature = next(item for item in meta["features"] if item["unit"] == "%")
    payload = demo_payload(client)
    payload["features"][feature["key"]] = float(feature["hard_max"]) + 1.0
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["fields"][0]["code"] == "OUT_OF_HARD_RANGE"


def test_request_validation_error(client):
    response = client.post("/api/v1/predict", json={"features": {}, "chronological_age": 10})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_not_found_shapes(client):
    api = client.get("/api/v1/does-not-exist")
    assert api.status_code == 404
    assert api.headers["content-type"].startswith("application/json")
    page = client.get("/does-not-exist")
    assert page.status_code == 404
    assert page.headers["content-type"].startswith("text/html")


def test_security_headers(client):
    response = client.get("/")
    csp = response.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp
    assert "unsafe-inline" not in csp
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"


def test_no_external_resource_tags(client):
    html = client.get("/").text
    assert not re.search(
        r'<(?:link|script)[^>]+(?:href|src)="https?://', html, re.I
    )
    assert "/static/css/app.css" in html
    assert "/static/js/app.js" in html


def test_static_assets(client):
    css = client.get("/static/css/app.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]
    js = client.get("/static/js/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]


def test_openapi_available(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["version"] == __version__
