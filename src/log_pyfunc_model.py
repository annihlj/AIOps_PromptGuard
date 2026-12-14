"""Log the final model as an MLflow pyfunc model with a fixed input / output schema (one-off).

Run from the project folder (venv active, .env filled in):
    python src/log_pyfunc_model.py

What it does:
1. downloads the adapter folder model/ of the final training run, BY RUN ID (never by run name:
   two runs share the name xlmr_lora_benign_templates)
2. checks that promptguard_config.json matches the wrapper (threshold 0.5, max_length 128) and
   that its fingerprints / policy version match the parameters of the training run
3. starts a NEW run in the experiment "promptguard" and logs the wrapper (src/promptguard_model.py)
   with the MLflow signature, the pinned packages of requirements-inference.txt and the tags
   source_run_id, git_commit, policy_version and the data fingerprints

It does NOT train, does NOT change the training run, does NOT register the model and does NOT
evaluate the test set. Registering (alias "champion") is a separate, deliberate step.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from promptguard_model import (ADAPTER_ARTIFACT, INPUT_COLUMN, PromptGuardModel,  # noqa: E402
                               check_config)

SOURCE_RUN_ID = "722a01b2e847445f81c44a83d37cad97"   # encoder run 2, selected in Milestone 5
EXPERIMENT = "promptguard"
RUN_NAME = "promptguard_final_pyfunc"
ADAPTER_DIR = PROJECT_DIR / "models" / f"run_{SOURCE_RUN_ID[:8]}"   # not in Git (models/*/)
# values in promptguard_config.json that must equal the parameters of the training run
CHECKED_KEYS = ["base_model", "base_model_revision", "split_fingerprint", "harmless_fingerprint",
                "policy_version", "git_commit"]

SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("string", INPUT_COLUMN)]),
    outputs=Schema([ColSpec("string", "decision"),        # allow | warn | block
                    ColSpec("double", "confidence"),      # probability of the decision
                    ColSpec("double", "latency_ms")]),    # time for this prompt
)


def git_commit() -> str:
    """Current commit of this repository, with "-dirty" if there are uncommitted changes."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR,
                          capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_DIR,
                           capture_output=True, text=True, check=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def pip_requirements() -> list[str]:
    lines = (PROJECT_DIR / "requirements-inference.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true",
                        help="log again although a packaging run for the source run already exists")
    args = parser.parse_args()
    # MLflow prints an emoji at the end of a run; the Windows console (cp1252) cannot show it
    sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv(PROJECT_DIR / ".env")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = mlflow.MlflowClient()

    # ---- 1. the training run, by run id
    source = client.get_run(SOURCE_RUN_ID)
    print(f"Source run: {source.info.run_name} ({SOURCE_RUN_ID}), started by {source.data.tags.get('mlflow.user')}")
    experiment = mlflow.set_experiment(EXPERIMENT)
    existing = client.search_runs([experiment.experiment_id],
                                  filter_string=f"tags.source_run_id = '{SOURCE_RUN_ID}'")
    if existing and not args.force:
        raise SystemExit(f"A packaging run for {SOURCE_RUN_ID} already exists: "
                         f"{[run.info.run_id for run in existing]}. Use --force to log another one.")

    adapter = Path(mlflow.artifacts.download_artifacts(run_id=SOURCE_RUN_ID, artifact_path="model",
                                                       dst_path=str(ADAPTER_DIR)))
    cfg = json.loads((adapter / "promptguard_config.json").read_text(encoding="utf-8"))

    # ---- 2. checks
    check_config(cfg)
    params = source.data.params
    different = {key: (cfg.get(key), params.get(key)) for key in CHECKED_KEYS if cfg.get(key) != params.get(key)}
    if different:
        raise SystemExit(f"promptguard_config.json differs from the training run (config, run): {different}")
    print("Config and fingerprints match the training run.")

    # ---- 3. new run with the pyfunc model
    tags = {
        "source_run_id": SOURCE_RUN_ID,
        "source_run_name": source.info.run_name,
        "git_commit": cfg["git_commit"],                 # commit the model was trained with
        "packaging_git_commit": git_commit(),            # commit of this wrapper
        "policy_version": cfg["policy_version"],
        "split_fingerprint": cfg["split_fingerprint"],
        "harmless_fingerprint": cfg["harmless_fingerprint"],
        "short_prompts_fingerprint": params["short_prompts_fingerprint"],
        "milestone": "final",
        "experiment_part": "pyfunc_packaging",
        "candidate": "false",                            # not a new model, a package of an existing one
    }
    with mlflow.start_run(run_name=RUN_NAME, tags=tags) as run:
        mlflow.log_params({"base_model": cfg["base_model"], "base_model_revision": cfg["base_model_revision"],
                           "block_threshold": cfg["block_threshold"], "max_length": cfg["max_length"],
                           "classes": ",".join(cfg["classes"])})
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=PromptGuardModel(),
            artifacts={ADAPTER_ARTIFACT: str(adapter)},
            code_paths=[str(PROJECT_DIR / "src" / "promptguard_model.py"),
                        str(PROJECT_DIR / "src" / "encoder_utils.py")],
            signature=SIGNATURE,
            input_example=pd.DataFrame({INPUT_COLUMN: ["Fasse das Protokoll in fünf Stichpunkten zusammen."]}),
            pip_requirements=pip_requirements(),
        )
    print(f"\nLogged run {RUN_NAME}: {run.info.run_id}")
    print(f"Model URI: {info.model_uri}")
    print("Not registered. Next: python src/verify_pyfunc_model.py --run-id", run.info.run_id)


if __name__ == "__main__":
    main()
