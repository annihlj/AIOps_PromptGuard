"""PromptGuard REST API: prompt in, allow / warn / block out (FastAPI).

Start from the project folder (packages from requirements-app.txt):
    uvicorn app.api:app --reload
Without a DagsHub token (local adapter folder instead of the registry):
    PROMPTGUARD_ADAPTER_DIR=models/run_722a01b2/model uvicorn app.api:app --reload
Another registered version than champion (e.g. to try a new version before it is released):
    PROMPTGUARD_MODEL_URI=models:/promptguard/2 uvicorn app.api:app --reload
Interactive documentation: http://127.0.0.1:8000/docs

Endpoints:
    POST /predict  {"prompt": "..."}  ->  {"decision": "allow" | "warn" | "block", "confidence": float, "latency_ms": float}
    GET  /health                      ->  is the API running, is the model loaded, which model version

Status codes of /predict:
    200  ok
    422  wrong input: field missing, not a string, empty / only spaces, longer than MAX_PROMPT_CHARS, no JSON
    500  the model failed on this prompt
    503  the model could not be loaded at startup

The model is loaded ONCE at startup, not per request. If loading fails, the API still starts:
/health then reports "degraded" and /predict answers 503.

Privacy: the prompt text is never written to a log or a file and is not repeated in error messages.
log_request() (src/request_log.py, package D) only gets the decision, confidence, latency and the prompt length.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
import request_log  # noqa: E402

# Longest accepted prompt in characters (the model only reads the first 128 tokens anyway)
MAX_PROMPT_CHARS = int(os.getenv("PROMPTGUARD_MAX_PROMPT_CHARS", "4000"))

logger = logging.getLogger("promptguard.api")


# ---------- model loading ----------

@dataclass
class LoadedModel:
    """What the API needs from the model: a predictor with predict_one(), where it came from, its version."""
    predictor: object                 # predict.Predictor (or a fake in the tests)
    source: str
    version: str | None


def load_model() -> LoadedModel:
    """Loads the final model like the app and the smoke tests do.

    PROMPTGUARD_ADAPTER_DIR set -> local adapter folder; otherwise PROMPTGUARD_MODEL_URI from MLflow,
    default models:/promptguard@champion.
    """
    from predict import Predictor

    adapter_dir = os.getenv("PROMPTGUARD_ADAPTER_DIR")
    if adapter_dir:
        predictor = Predictor(adapter_dir=adapter_dir)
        return LoadedModel(predictor, predictor.source, f"local adapter folder {adapter_dir}")

    predictor = Predictor(model_uri=os.getenv("PROMPTGUARD_MODEL_URI"))
    version = None
    try:
        # "models:/promptguard@champion" -> version behind the alias, "models:/promptguard/2" -> "2"
        name_part = predictor.source.removeprefix("models:/")
        if "@" in name_part:
            from mlflow import MlflowClient
            name, alias = name_part.split("@", 1)
            version = MlflowClient().get_model_version_by_alias(name, alias).version
        elif "/" in name_part:
            version = name_part.split("/", 1)[1]
    except Exception:                 # the model is loaded, only the version number is unknown
        logger.warning("Could not read the model version of %s", predictor.source)
    return LoadedModel(predictor, predictor.source, str(version) if version is not None else None)


# ---------- request / response schemas ----------

class PredictRequest(BaseModel):
    # strict: a number is NOT silently turned into text
    model_config = ConfigDict(strict=True)

    prompt: Annotated[str, Field(min_length=1, max_length=MAX_PROMPT_CHARS,
                                 description=f"Text to check, 1 to {MAX_PROMPT_CHARS} characters")]

    @field_validator("prompt")
    @classmethod
    def not_only_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty or only whitespace")
        return value


class PredictResponse(BaseModel):
    decision: Literal["allow", "warn", "block"]
    confidence: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_source: str | None
    model_version: str | None
    max_prompt_chars: int


# ---------- app ----------

def create_app(loader: Callable[[], LoadedModel] = load_model) -> FastAPI:
    """Builds the API. The tests pass their own loader (a fake model) instead of the real one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        try:
            app.state.model = loader()
            logger.info("Model loaded: %s (version %s)", app.state.model.source, app.state.model.version)
        except (Exception, SystemExit):   # Predictor raises SystemExit when .env is missing
            logger.exception("Model could not be loaded: /predict answers 503 until the API is restarted")
        yield

    app = FastAPI(title="PromptGuard API", version="1.0",
                  summary="Checks a prompt for personal data before it is sent to an external AI service.",
                  lifespan=lifespan)
    model_lock = threading.Lock()         # one prediction at a time on the shared model

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # like FastAPI's default 422 answer, but WITHOUT the "input" field: the prompt is not echoed back
        errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", "")}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        model: LoadedModel | None = request.app.state.model
        return HealthResponse(status="ok" if model else "degraded",
                              model_loaded=model is not None,
                              model_source=model.source if model else None,
                              model_version=model.version if model else None,
                              max_prompt_chars=MAX_PROMPT_CHARS)

    @app.post("/predict", response_model=PredictResponse,
              responses={422: {"description": "Wrong input"}, 500: {"description": "Prediction failed"},
                         503: {"description": "Model not loaded"}})
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        model: LoadedModel | None = request.app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded, see GET /health")

        try:
            with model_lock:
                row = model.predictor.predict_one(body.prompt)
            result = PredictResponse(decision=row["decision"],
                                     confidence=round(float(row["confidence"]), 4),
                                     latency_ms=round(float(row["latency_ms"]), 1))
        except Exception:
            logger.exception("Prediction failed (prompt not logged)")
            raise HTTPException(status_code=500, detail="Prediction failed") from None

        try:
            request_log.log_request(decision=result.decision, confidence=result.confidence,
                                    latency_ms=result.latency_ms, prompt_chars=len(body.prompt),
                                    model_version=model.version)
        except Exception:                 # logging must never break a prediction
            logger.warning("log_request failed", exc_info=True)

        return result

    return app


app = create_app()
