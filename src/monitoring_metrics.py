"""Read the API's JSONL log and compute metrics for the selected requests."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from request_log import DECISIONS, ERRORS

COLUMNS = ["day", "version", "outcome", "confidence", "latency_ms", "error"]


def _parse(line: bytes) -> tuple:
    """Extract only the columns needed for aggregation. Do not retain request IDs or raw rows."""
    row = json.loads(line)
    timestamp = datetime.fromisoformat(row["timestamp"])
    if timestamp.tzinfo is None or not row["request_id"]:
        raise ValueError("Missing timezone or request ID")
    day = timestamp.astimezone(timezone.utc).date()
    version = row["model_version"]
    if version is None:
        version = "Unknown"
    elif version == "local":
        version = "Local"
    elif isinstance(version, str) and version.isdecimal():
        version = f"v{version}"
    else:
        raise ValueError("Unexpected model version")

    decision, confidence, latency = row["decision"], row["confidence"], row["latency_ms"]
    error = row["error"]
    if error is not None:
        if error not in ERRORS or any(v is not None for v in (decision, confidence, latency)):
            raise ValueError("Invalid error row")
        return day, version, "error", None, None, error

    if decision not in DECISIONS or not 0 <= confidence <= 1 or not math.isfinite(latency) or latency < 0:
        raise ValueError("Invalid prediction")
    return day, version, decision, confidence, latency, None


def read_log(path: Path) -> tuple[pd.DataFrame, int]:
    """A missing file is normal before the first request. Count malformed rows without printing them."""
    rows = []
    skipped = 0
    try:
        with path.open("rb") as file:
            for line in file:
                try:
                    rows.append(_parse(line))
                except (ValueError, KeyError, TypeError, OverflowError):
                    # An in-progress write can become readable on the next reload.
                    skipped += 1
    except FileNotFoundError:
        pass
    return pd.DataFrame(rows, columns=COLUMNS), skipped


def summary(data: pd.DataFrame) -> dict:
    """Errors count towards traffic and error rate. Only successful calls have a model decision."""
    success = data[data.outcome != "error"]
    counts = success.outcome.value_counts()
    errors = len(data) - len(success)
    return {
        "requests": len(data),
        "errors": errors,
        "error_rate": errors / len(data) if len(data) else None,
        **{label: counts.get(label, 0) / len(success) if len(success) else None for label in DECISIONS},
        "p95": success.latency_ms.quantile(0.95) if len(success) else None,
        "confidence": success.confidence.mean() if len(success) else None,
    }


def daily_metrics(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate first so only counts and percentiles reach the browser."""
    traffic = data.groupby(["day", "outcome"]).size().reset_index(name="requests")
    success = data[data.outcome != "error"]
    if success.empty:
        return traffic, pd.DataFrame(columns=["day", "version", "p95"])
    latency = success.groupby(["day", "version"]).latency_ms.quantile(0.95).reset_index(name="p95")
    return traffic, latency
