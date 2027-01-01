"""One private JSON line per POST /predict. Never pass a request body or exception here."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

PROJECT_DIR = Path(__file__).resolve().parent.parent
DECISIONS = ("allow", "warn", "block")
ERRORS = ("invalid_input", "prompt_too_long", "prediction_failed", "model_unavailable")
_write_lock = threading.Lock()


def log_path() -> Path:
    """API and dashboard use the same path even when started from different directories."""
    return PROJECT_DIR / os.getenv("PROMPTGUARD_LOG_PATH", "logs/requests.jsonl")


def log_request(*, model_version: str | None, decision: str | None = None,
                confidence: float | None = None, latency_ms: float | None = None,
                error: str | None = None) -> None:
    """Append metadata only. Failed predictions have no decision, confidence or model time."""
    if error is None:
        if decision not in DECISIONS or confidence is None or latency_ms is None:
            raise ValueError("Missing or invalid prediction")
        if not 0 <= confidence <= 1 or latency_ms < 0:
            raise ValueError("Invalid prediction metrics")
    elif error not in ERRORS or any(v is not None for v in (decision, confidence, latency_ms)):
        raise ValueError("Invalid prediction error")

    # The API's local version string contains a machine-specific directory. Keep it private.
    if model_version and model_version.startswith("local adapter folder "):
        model_version = "local"
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": str(uuid4()),
        "decision": decision,
        "confidence": confidence,
        "latency_ms": latency_ms,
        "model_version": model_version,
        "error": error,
    }
    line = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
    path = log_path()
    with _write_lock:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(line)
