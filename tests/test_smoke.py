"""Smoke test of the final PromptGuard model: it loads, the schema is right, three examples are right.

Run from the project folder (packages from requirements-app.txt):
    python -m pytest tests/                                   # registered model models:/promptguard@champion
    PROMPTGUARD_ADAPTER_DIR=models/run_722a01b2/model python -m pytest tests/   # without a DagsHub token
    PROMPTGUARD_MODEL_URI=models:/promptguard/2 python -m pytest tests/          # a new version before release

The first run downloads the base model xlm-roberta-base from Hugging Face (internet needed once).
This is NOT an evaluation: the official test set is not used.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from predict import Predictor  # noqa: E402

DECISIONS = {"allow", "warn", "block"}
OUTPUT_KEYS = {"decision", "confidence", "latency_ms"}

# One clear example per decision (not from the test set, not from our own evaluation prompts)
EXAMPLES = [
    ("Fasse das Protokoll in fünf Stichpunkten zusammen.", "allow"),
    ("Schreib eine Mail an anna.schmidt@firma.de wegen Montag.", "warn"),
    ("Meine IBAN ist DE89 3704 0044 0532 0130 00, bitte prüfen.", "block"),
]


def _has_mlflow_login() -> bool:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_DIR / ".env")
    return bool(os.getenv("MLFLOW_TRACKING_URI")) and not os.getenv("MLFLOW_TRACKING_PASSWORD", "").startswith("<")


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    """Loads the model once for all tests of this file."""
    adapter_dir = os.getenv("PROMPTGUARD_ADAPTER_DIR")
    if adapter_dir:
        return Predictor(adapter_dir=adapter_dir)
    if not _has_mlflow_login():
        pytest.skip("No MLflow login in .env: set PROMPTGUARD_ADAPTER_DIR to a local adapter folder.")
    return Predictor(model_uri=os.getenv("PROMPTGUARD_MODEL_URI"))   # default models:/promptguard@champion


def test_model_loads(predictor):
    assert predictor.source


def test_output_schema(predictor):
    rows = predictor.predict(["Wie formuliere ich eine höfliche Absage?", ""])
    assert len(rows) == 2                                     # one row per prompt, also for an empty prompt
    for row in rows:
        assert set(row) == OUTPUT_KEYS
        assert row["decision"] in DECISIONS
        assert isinstance(row["confidence"], float) and 0.0 <= row["confidence"] <= 1.0
        assert isinstance(row["latency_ms"], float) and row["latency_ms"] > 0


def test_mlflow_signature(predictor):
    if predictor.pyfunc_model is None:
        pytest.skip("Loaded from a local adapter folder: no MLflow signature.")
    signature = predictor.pyfunc_model.metadata.signature
    assert signature.inputs.input_names() == ["prompt"]
    assert signature.outputs.input_names() == ["decision", "confidence", "latency_ms"]


@pytest.mark.parametrize(("prompt", "expected"), EXAMPLES, ids=[e for _, e in EXAMPLES])
def test_examples(predictor, prompt, expected):
    assert predictor.predict_one(prompt)["decision"] == expected
