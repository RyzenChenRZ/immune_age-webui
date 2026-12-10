"""FastAPI application factory and production entry point."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.core.artifacts import load_bundle
from app.core.predictor import Predictor
from app.web.routes import router as web_router
from app.web.templates import templates

logger = logging.getLogger("immune_age")

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; "
        "script-src 'self'; connect-src 'self'; font-src 'self'; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
}


def _error_page(request: Request, status_code: int, message: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "request": request,
            "status_code": status_code,
            "message": message,
            "page": "error",
        },
        status_code=status_code,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = None
        app.state.predictor = None
        app.state.load_error = None
        try:
            bundle = load_bundle(settings.model_dir)
            app.state.bundle = bundle
            app.state.predictor = Predictor(bundle)
            logger.info(
                "Model ready version=%s features=%d",
                bundle.model_version,
                len(bundle.feature_keys),
            )
        except Exception as exc:  # keep the process alive for /healthz and diagnostics
            app.state.load_error = str(exc)
            logger.exception("Model could not be loaded")
        yield

    app = FastAPI(
        title="Immune Age Prediction",
        description="Research-grade immune age estimation from peripheral blood immune markers.",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    figures_dir = Path(settings.model_dir) / "figures"
    if figures_dir.exists():
        app.mount("/model-assets", StaticFiles(directory=figures_dir), name="model-assets")

    app.include_router(api_router)
    app.include_router(web_router)

    @app.middleware("http")
    async def observability_and_headers(request: Request, call_next):
        request_id = uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled request error id=%s path=%s", request_id, request.url.path)
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        for key, value in SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        if settings.app_env == "production":
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        logger.info(
            "%s %s %s %.1fms id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    @app.get("/healthz", tags=["ops"])
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"])
    def readyz():
        predictor = getattr(app.state, "predictor", None)
        if predictor is None:
            detail = getattr(app.state, "load_error", "model not loaded")
            if settings.app_env == "production":
                detail = "model not loaded"
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "detail": detail},
            )
        return {
            "status": "ready",
            "model_version": predictor.model_info["version"],
        }

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/api/"):
            fields = []
            for error in exc.errors():
                location = error.get("loc", ())
                key = str(location[-1]) if location else "request"
                fields.append(
                    {
                        "key": key,
                        "code": "INVALID_REQUEST",
                        "message_zh": "请求格式不正确。",
                        "message_en": "Invalid request payload.",
                    }
                )
            return JSONResponse(
                status_code=422,
                content={
                    "error": {
                        "code": "VALIDATION_ERROR",
                        "message": "输入不合法",
                        "message_en": "Invalid input",
                        "fields": fields,
                    }
                },
            )
        return _error_page(request, 400, "请求不合法 / Invalid request")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        if request.url.path.startswith("/api/"):
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "code": "HTTP_ERROR",
                        "message": str(exc.detail),
                        "fields": [],
                    }
                },
            )
        return _error_page(request, exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.exception("Unexpected error id=%s", getattr(request.state, "request_id", "-"))
        if request.url.path.startswith("/api/"):
            return JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "code": "INTERNAL_ERROR",
                        "message": "服务内部错误，请稍后重试。",
                        "message_en": "Internal server error. Please try again.",
                        "fields": [],
                    }
                },
            )
        return _error_page(request, 500, "服务暂时不可用 / Service temporarily unavailable")

    return app


app = create_app()
