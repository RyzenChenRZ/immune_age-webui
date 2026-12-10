"""Server-rendered pages."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from app.web.templates import templates

router = APIRouter()


def _bundle(request: Request):
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded or not ready")
    return bundle


def _figure_names(bundle) -> list[str]:
    figures_dir = Path(bundle.model_dir) / "figures"
    if not figures_dir.exists():
        return []
    return sorted(p.name for p in figures_dir.glob("*.png"))


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    bundle = _bundle(request)
    meta = bundle.public_meta()
    context = {
        "request": request,
        "meta": meta,
        "model": meta["model"],
        "metrics": meta["metrics"],
        "conformal": meta["conformal"],
        "demo": meta["demo"],
        "age_range": meta["age_range"],
        "groups": bundle.grouped_features(),
        "features": meta["features"],
        "figures": _figure_names(bundle),
        "page": "predict",
    }
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@router.get("/model-card", response_class=HTMLResponse)
def model_card(request: Request):
    bundle = _bundle(request)
    meta = bundle.public_meta()
    context = {
        "request": request,
        "meta": meta,
        "model": meta["model"],
        "metrics": meta["metrics"],
        "conformal": meta["conformal"],
        "features": meta["features"],
        "figures": _figure_names(bundle),
        "page": "model-card",
    }
    return templates.TemplateResponse(request=request, name="model_card.html", context=context)
