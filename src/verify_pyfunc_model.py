"""Check that the logged pyfunc model gives EXACTLY the decisions of the original training run.

Run from the project folder (venv active, .env filled in):
    python src/verify_pyfunc_model.py --run-id <packaging run id>          # only check
    python src/verify_pyfunc_model.py --run-id <packaging run id> --log    # + result as tags on that run

Data: our 600 own German prompts (data/own_prompts.csv). NOT the official test set.

1. Reference = the original way the run's results were computed (src/evaluate_own_prompts.py):
   encoder_utils on the adapter of the training run (downloaded by run id), in batches.
   The reference itself is checked against the training run: its logged own_prompts_all_* metrics
   (548 of 600) and its artifact own_prompts_wrong.csv (the wrong v1 prompts).
2. Candidate = the logged pyfunc model, loaded from MLflow like src/predict.py does, one prompt at a time.
3. Passed only if all 600 decisions are identical.

Version 2 (packaging run with the tag model_variant = onnx_int8): int8 is ALLOWED to decide a few prompts
differently from the training run; how many is measured by src/compare_versions.py. Here the reference is
the locally built folder models/promptguard_v2_onnx_int8 (ONNX Runtime, in batches): the check proves that
logging / loading from MLflow changed nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from encoder_utils import load_model, predict_proba, predict_with_threshold  # noqa: E402
from log_pyfunc_model import ADAPTER_DIR, SOURCE_RUN_ID                       # noqa: E402
from predict import Predictor                                                 # noqa: E402

REPORT = PROJECT_DIR / "reports" / "final_pyfunc_own_prompts_check.csv"
REPORT_V2 = PROJECT_DIR / "reports" / "v2_onnx_int8_pyfunc_own_prompts_check.csv"
V2_DIR = PROJECT_DIR / "models" / "promptguard_v2_onnx_int8"


def verify_v2(args, candidate: Predictor, own: pd.DataFrame) -> None:
    """Version 2: the logged model must decide exactly like the locally built ONNX int8 folder."""
    # Load onnx_utils from THIS repository under its own name: loading the logged model has already imported
    # the copy stored in the model ("onnx_utils"), and Python would reuse that copy.
    import importlib.util
    spec = importlib.util.spec_from_file_location("onnx_utils_repo", PROJECT_DIR / "src" / "onnx_utils.py")
    repo_onnx_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repo_onnx_utils)
    OnnxEncoder = repo_onnx_utils.OnnxEncoder
    prompts, expected = own["prompt"].tolist(), own["expected_decision"].to_numpy()
    cand = pd.DataFrame(candidate.predict(prompts))
    encoder = OnnxEncoder(V2_DIR)
    proba = encoder.predict_proba(prompts, encoder.cfg["max_length"])
    ref = predict_with_threshold(proba, encoder.cfg["classes"], encoder.cfg["block_threshold"])
    same = cand["decision"].to_numpy() == ref
    ref_conf = proba[np.arange(len(ref)), [encoder.cfg["classes"].index(d) for d in ref]]
    max_diff = float(np.abs(cand["confidence"].to_numpy() - ref_conf).max())
    correct = int((cand["decision"].to_numpy() == expected).sum())
    print(f"\nReference (local folder {V2_DIR.name}): {int((ref == expected).sum())} of {len(own)} correct")
    print(f"pyfunc model:                  {correct} of {len(own)} correct")
    print(f"identical decisions:           {int(same.sum())} of {len(own)}")
    print(f"max. difference of confidence: {max_diff:.2e}  (logged vs. local model)")
    REPORT_V2.parent.mkdir(exist_ok=True)
    own[["id", "version", "expected_decision"]].assign(
        reference=ref, pyfunc=cand["decision"], confidence=cand["confidence"].round(4), identical=same
    ).to_csv(REPORT_V2, index=False)
    print(f"Saved: {REPORT_V2.relative_to(PROJECT_DIR)}")
    if not same.all():
        print(f"\nCHECK FAILED: {int((~same).sum())} decisions differ between the logged model and the local folder.")
        raise SystemExit(1)
    print("\nCHECK PASSED: the logged version 2 decides exactly like the locally built int8 model.")
    if args.log:
        client = mlflow.MlflowClient()
        client.set_tag(args.run_id, "own_prompts_check", f"passed: {correct}/{len(own)} correct, "
                                                         f"{int(same.sum())}/{len(own)} identical to {V2_DIR.name}")
        client.set_tag(args.run_id, "own_prompts_check_max_conf_diff", f"{max_diff:.2e}")
        print("Result written as tags to the packaging run.")


def logged_model_uri(run_id: str) -> str:
    """URI "models:/m-..." of the model logged in the packaging run (connects to MLflow first)."""
    Predictor.connect()
    run = mlflow.MlflowClient().get_run(run_id)
    models = mlflow.search_logged_models(experiment_ids=[run.info.experiment_id],
                                         filter_string=f"source_run_id = '{run_id}'", output_format="list")
    if len(models) != 1:
        raise SystemExit(f"Expected one logged model in run {run_id}, found {len(models)}.")
    return models[0].model_uri


def summary(expected: np.ndarray, pred: np.ndarray) -> dict:
    def recall(c):
        return float((pred[expected == c] == c).mean())
    return {"accuracy": float((pred == expected).mean()), "recall_allow": recall("allow"),
            "recall_warn": recall("warn"), "recall_block": recall("block")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="run id of the packaging run (src/log_pyfunc_model.py)")
    parser.add_argument("--log", action="store_true", help="write the result as tags to the packaging run")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    own = pd.read_csv(PROJECT_DIR / "data" / "own_prompts.csv")
    prompts, expected = own["prompt"].tolist(), own["expected_decision"].to_numpy()
    print(f"{len(own)} own prompts")

    # ---- candidate: the logged pyfunc model from MLflow, found by the packaging run id
    # (DagsHub does not resolve "runs:/<id>/model" for MLflow 3 models, so we look up "models:/m-...")
    candidate = Predictor(model_uri=logged_model_uri(args.run_id))
    client = mlflow.MlflowClient()
    if client.get_run(args.run_id).data.tags.get("source_run_id") != SOURCE_RUN_ID:
        raise SystemExit(f"Run {args.run_id} is not a packaging run of {SOURCE_RUN_ID}.")
    print(f"pyfunc model: {candidate.source}")
    if client.get_run(args.run_id).data.tags.get("model_variant") == "onnx_int8":
        verify_v2(args, candidate, own)
        return
    cand = pd.DataFrame(candidate.predict(prompts))

    # ---- reference: original code path on the adapter of the training run
    adapter = Path(mlflow.artifacts.download_artifacts(run_id=SOURCE_RUN_ID, artifact_path="model",
                                                       dst_path=str(ADAPTER_DIR)))
    model, tokenizer, cfg = load_model(adapter, device="cpu", merge=True)
    proba = predict_proba(model, tokenizer, prompts, cfg["max_length"])
    ref = predict_with_threshold(proba, cfg["classes"], cfg["block_threshold"])

    problems = []
    # reference vs. metrics logged in the training run
    source = client.get_run(SOURCE_RUN_ID).data.metrics
    ref_summary = summary(expected, ref)
    for key, value in ref_summary.items():
        logged = source.get(f"own_prompts_all_{key}")
        if logged is None or abs(logged - value) > 1e-9:
            problems.append(f"reference {key} = {value:.4f}, training run logged {logged}")
    # reference vs. the wrong v1 prompts saved by the training notebook
    wrong_v1 = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=SOURCE_RUN_ID,
                                                               artifact_path="own_prompts_wrong.csv"))
    ref_wrong_v1 = own.assign(predicted=ref)[(ref != expected) & (own["version"] == "v1").to_numpy()]
    if sorted(zip(ref_wrong_v1["id"], ref_wrong_v1["predicted"])) != sorted(zip(wrong_v1["id"], wrong_v1["predicted"])):
        problems.append("reference wrong v1 prompts differ from own_prompts_wrong.csv of the training run")

    # candidate vs. reference
    same = cand["decision"].to_numpy() == ref
    ref_conf = proba[np.arange(len(ref)), [cfg["classes"].index(d) for d in ref]]
    max_diff = float(np.abs(cand["confidence"].to_numpy() - ref_conf).max())
    if not same.all():
        problems.append(f"{int((~same).sum())} decisions differ between pyfunc model and reference")

    correct = int((cand["decision"].to_numpy() == expected).sum())
    print(f"\nReference (training run code): {int((ref == expected).sum())} of {len(own)} correct, "
          + ", ".join(f"{k} {v:.4f}" for k, v in ref_summary.items()))
    print(f"pyfunc model:                  {correct} of {len(own)} correct")
    print(f"identical decisions:           {int(same.sum())} of {len(own)}")
    print(f"max. difference of confidence: {max_diff:.2e}  (batch vs. one prompt at a time)")
    print(f"wrong prompts identical:       {bool(same.all())}  ({int((cand['decision'].to_numpy() != expected).sum())} wrong)")
    print(f"latency per prompt (ms):       p50 {cand['latency_ms'].median():.1f}, "
          f"p95 {cand['latency_ms'].quantile(0.95):.1f}  (this laptop, informative only)")

    REPORT.parent.mkdir(exist_ok=True)
    own[["id", "version", "expected_decision"]].assign(
        reference=ref, pyfunc=cand["decision"], confidence=cand["confidence"].round(4), identical=same
    ).to_csv(REPORT, index=False)
    print(f"Saved: {REPORT.relative_to(PROJECT_DIR)}")

    if problems:
        print("\nCHECK FAILED:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("\nCHECK PASSED: the pyfunc model gives exactly the decisions of the training run.")
    if args.log:
        client.set_tag(args.run_id, "own_prompts_check", f"passed: {correct}/{len(own)} correct, "
                                                         f"{int(same.sum())}/{len(own)} identical to {SOURCE_RUN_ID[:8]}")
        client.set_tag(args.run_id, "own_prompts_check_max_conf_diff", f"{max_diff:.2e}")
        print("Result written as tags to the packaging run.")


if __name__ == "__main__":
    main()
