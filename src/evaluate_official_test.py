"""Evaluate the frozen PromptGuard champion on the official ai4privacy test split.

Place this file in src/ and run `python src/evaluate_official_test.py` from the
project root with the project's .venv, data files, and DagsHub .env configured.
The script creates one MLflow run and saves an aggregate JSON report locally.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient
from sklearn.metrics import confusion_matrix, f1_score

from data_utils import POLICY_PATH, PROJECT_DIR, load_split, load_split_ids, split_fingerprint
from predict import ALIAS, DEFAULT_MODEL_URI, REGISTERED_MODEL, Predictor

EXPERIMENT = "promptguard"
RUN_NAME = "promptguard_official_test_v1"
TRACKING_URI = "https://dagshub.com/annihlj/AIOps_PromptGuard.mlflow"
PACKAGING_RUN_ID = "38255d008fbe4532be571c83f10155c1"
TRAINING_RUN_ID = "722a01b2e847445f81c44a83d37cad97"
MODEL_VERSION = "1"
POLICY_VERSION = "0.1"
TEST_FINGERPRINT = "6afd6a257de1"
TEST_SIZE = 31_385
LABELS = ["allow", "warn", "block"]
REPORT_PATH = PROJECT_DIR / "reports" / "official_test_v1.json"
BATCH_SIZE = 64


def load_official_test() -> pd.DataFrame:
    if split_fingerprint() != TEST_FINGERPRINT:
        raise SystemExit("The split fingerprint differs from the official split.")
    with POLICY_PATH.open(encoding="utf-8") as policy_file:
        policy_version = str(yaml.safe_load(policy_file)["version"])
    if policy_version != POLICY_VERSION:
        raise SystemExit(f"Expected policy version {POLICY_VERSION}, found {policy_version}.")

    split_ids = load_split_ids()
    expected_ids = set(split_ids.loc[split_ids["split"] == "test", "id"])
    test = load_split("test")
    if len(expected_ids) != TEST_SIZE or len(test) != TEST_SIZE or set(test["id"]) != expected_ids:
        raise SystemExit(f"The test data must contain exactly the {TEST_SIZE:,} official IDs once.")
    if test[["source_text", "decision", "language"]].isna().any().any():
        raise SystemExit("Missing prompt, label, or language in the official test data.")
    if not test["source_text"].map(lambda prompt: isinstance(prompt, str) and bool(prompt.strip())).all():
        raise SystemExit("The official test data contains a missing or invalid prompt.")
    languages = set(test["language"])
    if languages != {"de", "en", "fr", "it"}:
        raise SystemExit(f"Unexpected languages in the official test data: {sorted(languages)}.")
    for subset in (test, test.loc[test["language"] == "de"]):
        if set(subset["decision"]) != set(LABELS):
            raise SystemExit("Each reported test group must include all three policy decisions.")
    return test


def check_champion(client: MlflowClient) -> None:
    version = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    if str(version.version) != MODEL_VERSION or version.run_id != PACKAGING_RUN_ID:
        raise SystemExit(f"{DEFAULT_MODEL_URI} does not point to the frozen Version {MODEL_VERSION}.")


def predict_test(predictor: Predictor, test: pd.DataFrame) -> pd.Series:
    prompts = test["source_text"].tolist()
    decisions = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[start : start + BATCH_SIZE]
        results = predictor.predict(batch)
        batch_decisions = [result["decision"] for result in results]
        if len(batch_decisions) != len(batch) or not set(batch_decisions).issubset(LABELS):
            raise RuntimeError("The registered model returned an invalid set of decisions.")
        decisions.extend(batch_decisions)
        if len(decisions) % 2048 == 0 or len(decisions) == len(prompts):
            print(f"Scored {len(decisions):,}/{len(prompts):,} prompts", flush=True)
    return pd.Series(decisions, index=test.index, name="prediction")


def summarize(y_true: pd.Series, y_pred: pd.Series) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    support = matrix.sum(axis=1)
    return {
        "n": len(y_true),
        "recall_block": float(matrix[2, 2] / support[2]),
        "false_block_allow": float(matrix[0, 2] / support[0]),
        "false_block_warn": float(matrix[1, 2] / support[1]),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "support": dict(zip(LABELS, support.tolist())),
        "confusion_matrix": matrix.tolist(),
    }


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, allow_nan=False)
        report_file.write("\n")


def main() -> None:
    Predictor.connect()
    if (
        mlflow.get_tracking_uri().rstrip("/") != TRACKING_URI
        or mlflow.get_registry_uri().rstrip("/") != TRACKING_URI
    ):
        raise SystemExit("Use the project's shared DagsHub tracking and registry URI.")

    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise SystemExit(f"The shared experiment {EXPERIMENT!r} was not found.")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
        run_view_type=ViewType.ALL,
        max_results=1,
    )
    if runs:
        existing = runs[0].info
        raise SystemExit(f"Official test run already exists: {existing.run_id} ({existing.status}).")
    if REPORT_PATH.exists():
        raise SystemExit(f"Official test results already exist at {REPORT_PATH}.")

    check_champion(client)
    test = load_official_test()
    predictor = Predictor(model_uri=DEFAULT_MODEL_URI)
    check_champion(client)
    params = {
        "dataset": "ai4privacy/pii-masking-200k",
        "split": "test",
        "split_fingerprint": TEST_FINGERPRINT,
        "policy_version": POLICY_VERSION,
        "model_uri": DEFAULT_MODEL_URI,
        "model_version": MODEL_VERSION,
        "packaging_run_id": PACKAGING_RUN_ID,
        "training_run_id": TRAINING_RUN_ID,
    }
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=RUN_NAME) as run:
        mlflow.log_params(params)
        predictions = predict_test(predictor, test)
        german = test["language"] == "de"
        groups = {
            "test": summarize(test["decision"], predictions),
            "test_de": summarize(test.loc[german, "decision"], predictions.loc[german]),
        }
        report = {
            "run_id": run.info.run_id,
            "parameters": params,
            "confusion_matrix_labels": LABELS,
            "results": groups,
        }
        save_report(REPORT_PATH, report)
        mlflow.log_artifact(str(REPORT_PATH))
        mlflow.log_metrics({
            f"{group}_{metric}": result[metric]
            for group, result in groups.items()
            for metric in ("n", "recall_block", "false_block_allow", "false_block_warn", "macro_f1")
        })

    for group, result in groups.items():
        print(
            f"{group} (n={result['n']:,}): block recall {result['recall_block']:.2%}, "
            f"false block rate (allow) {result['false_block_allow']:.2%}, "
            f"macro F1 {result['macro_f1']:.4f}"
        )
    print(f"MLflow run: {TRACKING_URI}/#/experiments/{experiment.experiment_id}/runs/{run.info.run_id}")
    print(f"Local report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
