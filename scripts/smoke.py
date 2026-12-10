"""Minimal deployment smoke test using only the standard library.

Usage:
    python scripts/smoke.py
    BASE_URL=https://immuneage.example.org python scripts/smoke.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def request(path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"{path} returned HTTP {exc.code}: {body}") from exc


def main() -> None:
    status, health = request("/healthz")
    assert status == 200 and health.get("status") == "ok", health

    status, ready = request("/readyz")
    assert status == 200 and ready.get("status") == "ready", ready

    status, meta = request("/api/v1/meta")
    assert status == 200 and 1 <= len(meta["features"]) <= 14, meta["model"]
    n_features = len(meta["features"])

    payload = json.loads((ROOT / "tests/fixtures/demo_request.json").read_text(encoding="utf-8"))
    status, result = request("/api/v1/predict", payload)
    assert status == 200, result
    prediction = result["prediction"]
    assert prediction["interval_80"][0] < prediction["age"] < prediction["interval_80"][1]
    assert len(result["contributions"]) == n_features

    print(f"OK {BASE_URL}")
    print(f"model={result['model']['version']} age={prediction['age']:.2f} "
          f"interval80={prediction['interval_80']}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"SMOKE FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
