"""PromptGuard prediction: prompt in, allow / warn / block out. No training code.

Run from the project folder (venv active, packages from requirements-inference.txt):

    # the registered final model (needs .env with a DagsHub token)
    python src/predict.py "Das WLAN-Passwort ist Kaffeebohne#42"

    # without a DagsHub token: a local adapter folder (e.g. unpacked from the submission)
    python src/predict.py --adapter-dir models/run_722a01b2/model "Meine PIN ist 4711"

    # any other MLflow model URI, e.g. the logged model before it is registered
    python src/predict.py --model-uri models:/m-<model_id> "Fasse den Text zusammen"

Output: one JSON line per prompt, e.g.
    {"decision": "block", "confidence": 0.98, "latency_ms": 41.2}

Input / output schema (also the MLflow signature of the model):
    input  {"prompt": str}
    output {"decision": "allow" | "warn" | "block", "confidence": float, "latency_ms": float}

The base model xlm-roberta-base is downloaded from Hugging Face on first use (internet needed once,
about 1 GB, then cached). The prompts are only printed as results, never stored or logged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
REGISTERED_MODEL = "promptguard"
ALIAS = "champion"
DEFAULT_MODEL_URI = f"models:/{REGISTERED_MODEL}@{ALIAS}"


class Predictor:
    """Loads the model once; predict() takes a list of prompts and returns a list of dicts."""

    def __init__(self, model_uri: str | None = None, adapter_dir: str | Path | None = None):
        if adapter_dir is not None:
            # fallback: the wrapper directly on a local adapter folder, no MLflow server needed
            sys.path.insert(0, str(PROJECT_DIR / "src"))
            from promptguard_model import PromptGuardModel
            wrapper = PromptGuardModel().load_from_dir(adapter_dir)
            self._predict = lambda df: wrapper.predict(None, df)
            self.source = f"adapter folder {adapter_dir}"
            self.pyfunc_model = None             # no MLflow model (and no signature) in this case
        else:
            import mlflow
            self.connect()
            model_uri = model_uri or DEFAULT_MODEL_URI
            model = mlflow.pyfunc.load_model(model_uri)
            self._predict = model.predict
            self.source = model_uri
            self.pyfunc_model = model            # gives access to the MLflow signature (tests)

    @staticmethod
    def connect() -> None:
        """Connect to the MLflow server in .env (shared DagsHub server)."""
        import mlflow
        from dotenv import load_dotenv
        load_dotenv(PROJECT_DIR / ".env")
        uri = os.getenv("MLFLOW_TRACKING_URI")
        if not uri:
            raise SystemExit("MLFLOW_TRACKING_URI is not set (.env missing). Without a DagsHub token use "
                             "--adapter-dir with a local adapter folder.")
        mlflow.set_tracking_uri(uri)

    def predict(self, prompts: list[str]) -> list[dict]:
        result = self._predict(pd.DataFrame({"prompt": list(prompts)}))
        return result.to_dict(orient="records")

    def predict_one(self, prompt: str) -> dict:
        return self.predict([prompt])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompts", nargs="+", help="one or more prompts (in quotes)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model-uri", help=f"MLflow model URI (default: {DEFAULT_MODEL_URI})")
    source.add_argument("--adapter-dir", help="local adapter folder instead of MLflow (no DagsHub token needed)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    predictor = Predictor(model_uri=args.model_uri, adapter_dir=args.adapter_dir)
    print(f"Model: {predictor.source}", file=sys.stderr)
    for row in predictor.predict(args.prompts):
        print(json.dumps({"decision": row["decision"],
                          "confidence": round(row["confidence"], 4),
                          "latency_ms": round(row["latency_ms"], 1)}))


if __name__ == "__main__":
    main()
