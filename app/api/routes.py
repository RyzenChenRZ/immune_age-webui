"""JSON API for prediction and metadata."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.core.errors import InputValidationError
from app.core.predictor import Predictor
from app.schemas import ErrorResponse, MetaResponse, PredictRequest, PredictResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["prediction"])


def get_predictor(request: Request) -> Predictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded or not ready")
    return predictor


@router.get(
    "/meta",
    response_model=MetaResponse,
    summary="Feature schema, model metrics and demo values",
)
def meta(request: Request) -> MetaResponse:
    predictor = get_predictor(request)
    return predictor.bundle.public_meta()


@router.post(
    "/predict",
    response_model=PredictResponse,
    responses={422: {"model": ErrorResponse}, 503: {"description": "Model not ready"}},
    summary="Predict immune age, conformal intervals and Shapley contributions",
)
def predict(payload: PredictRequest, request: Request):
    predictor = get_predictor(request)
    try:
        return predictor.predict(
            features=payload.features,
            chronological_age=payload.chronological_age,
            locale=payload.locale,
        )
    except InputValidationError as exc:
        return JSONResponse(
            status_code=422,
            content=predictor.issues_payload(exc.issues, payload.locale),
        )
    except Exception:
        logger.exception("Prediction failed")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "预测失败，请稍后重试" if payload.locale == "zh" else "Prediction failed",
                    "fields": [],
                }
            },
        )
