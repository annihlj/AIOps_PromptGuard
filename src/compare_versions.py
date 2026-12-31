"""Compare two model versions on THIS laptop: validation, own prompts, latency. Never the test set.

Run from the project folder (venv active):
    python src/compare_versions.py                         # v1 vs. v2, results in reports/
    python src/compare_versions.py --log --v1-run <packaging run id v1> --v2-run <packaging run id v2>
                                                           # + the same metrics into both MLflow runs
    python src/compare_versions.py --log-only --v1-run <id v1> --v2-run <id v2>
                                                           # log the saved reports/compare_v1_v2.csv, no new run

Defaults: v1 = models/run_722a01b2/model (PyTorch), v2 = models/promptguard_v2_onnx_int8 (ONNX int8),
built by  python src/log_pyfunc_model.py --variant onnx_int8.

Both versions are loaded with the SAME wrapper (src/promptguard_model.py, load_from_dir), so the only
difference is what promptguard_config.json switches on. Measured:
    1. Validation (ai4privacy validation + harmless validation, the same table as in training, about
       31,400 texts): the val_* metrics of the training run + the README columns (ai4privacy only).
       Sanity check: v1 on the CPU must reproduce the val_* metrics logged in the training run (GPU)
       up to 0.002, and own_prompts_all_* exactly. Otherwise nothing is logged.
    2. Own prompts (600, data/own_prompts.csv): the own_prompts_all_* metrics and the README counts.
    3. Latency: the 1,000 validation prompts of src/measure_latency.py, one prompt at a time on the CPU,
       through the wrapper's predict_one (= the time an API request needs). v1 and v2 take turns, several
       rounds, so both are measured under the same conditions. Close other programs while it runs.
    4. Decisions that differ between v1 and v2, model file size, loading time.
Then the release criteria (README, "Release a new model version") are checked and printed.

Output: reports/compare_v1_v2.csv (all numbers side by side) and reports/compare_v1_v2_differences.csv
(own prompts where v1 and v2 decide differently, without the prompt text of the validation set).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from encoder_utils import CLASSES, predict_with_threshold  # noqa: E402
from measure_latency import latency_prompts                # noqa: E402
from promptguard_model import BLOCK_THRESHOLD, PromptGuardModel  # noqa: E402
from train_utils import evaluate, load_train_val, own_metrics, own_rows  # noqa: E402

SOURCE_RUN_ID = "722a01b2e847445f81c44a83d37cad97"           # training run of version 1
DEFAULT_V1 = PROJECT_DIR / "models" / "run_722a01b2" / "model"
DEFAULT_V2 = PROJECT_DIR / "models" / "promptguard_v2_onnx_int8"
REPORT = PROJECT_DIR / "reports" / "compare_v1_v2.csv"
DIFF_REPORT = PROJECT_DIR / "reports" / "compare_v1_v2_differences.csv"

# Release criteria: the new version is "as good" and "faster" (agreed before measuring, see README)
MAX_DROP_MACRO_F1 = 0.005          # val_macro_f1
MAX_DROP_RECALL_BLOCK = 0.002      # val_recall_block and val_de_recall_block
MAX_DIFFERENT_DECISIONS = 0.01     # share of decisions that differ from v1 (validation and own prompts)
MIN_LATENCY_GAIN = 0.20            # p95 at least 20 % lower


def model_size_mb(model_dir: Path) -> float:
    """Size of the weights a version needs: the .onnx file, or adapter + base model (Hugging Face cache)."""
    cfg = json.loads((model_dir / "promptguard_config.json").read_text(encoding="utf-8"))
    if cfg.get("onnx_file"):
        return (model_dir / cfg["onnx_file"]).stat().st_size / 2**20
    from huggingface_hub import try_to_load_from_cache
    base = try_to_load_from_cache(cfg["base_model"], "model.safetensors", revision=cfg["base_model_revision"])
    files = [model_dir / "adapter_model.safetensors"] + ([Path(base)] if isinstance(base, str) else [])
    return sum(f.stat().st_size for f in files) / 2**20


def load(model_dir: Path) -> tuple[PromptGuardModel, float]:
    start = time.perf_counter()
    model = PromptGuardModel().load_from_dir(model_dir)
    return model, time.perf_counter() - start


def val_metrics(val: pd.DataFrame, pred: np.ndarray) -> dict:
    """The val_* metrics of src/train.py (chapter 9) + the ai4privacy-only columns of the README table."""
    y = val["decision"].to_numpy()
    is_pii = (val["origin"] == "ai4privacy").to_numpy()
    is_de = (val["language"] == "de").to_numpy()
    m = {f"val_{k}": v for k, v in evaluate(y, pred).items()}
    m["val_harmless_to_block"] = float((pred[~is_pii] == "block").mean())
    m["val_harmless_to_warn"] = float((pred[~is_pii] == "warn").mean())
    m["val_de_recall_block"] = recall_score(y[is_de], pred[is_de], labels=["block"], average="macro", zero_division=0)
    pii = evaluate(y[is_pii], pred[is_pii])
    m["val_ai4privacy_macro_f1"] = pii["macro_f1"]
    m["val_ai4privacy_recall_block"] = pii["recall_block"]
    m["val_ai4privacy_de_recall_block"] = recall_score(y[is_pii & is_de], pred[is_pii & is_de], labels=["block"],
                                                       average="macro", zero_division=0)
    return {k: float(v) for k, v in m.items()}


def measure_latency(models: dict[str, PromptGuardModel], prompts: list[str], rounds: int) -> dict[str, list[float]]:
    """One prompt at a time through predict_one; the versions take turns, round by round."""
    times = {name: [] for name in models}
    for model in models.values():                       # warm-up, not counted
        for prompt in prompts[:20]:
            model.predict_one(prompt)
    for r in range(rounds):
        order = list(models) if r % 2 == 0 else list(reversed(models))    # also swap who goes first
        for name in order:
            for prompt in prompts:
                start = time.perf_counter()
                models[name].predict_one(prompt)
                times[name].append((time.perf_counter() - start) * 1000)
        print(f"  round {r + 1}/{rounds}: " + ", ".join(f"{n} p95 {np.percentile(times[n][-len(prompts):], 95):.1f} ms"
                                                       for n in models))
    return times


def check_criteria(v1: dict, v2: dict) -> list[tuple[str, bool, str]]:
    def drop(key):
        return v1[key] - v2[key]
    return [
        ("val macro F1 at most 0.005 lower", drop("val_macro_f1") <= MAX_DROP_MACRO_F1,
         f"{v1['val_macro_f1']:.4f} -> {v2['val_macro_f1']:.4f}"),
        ("val recall block at most 0.002 lower", drop("val_recall_block") <= MAX_DROP_RECALL_BLOCK,
         f"{v1['val_recall_block']:.4f} -> {v2['val_recall_block']:.4f}"),
        ("val recall block (de) at most 0.002 lower", drop("val_de_recall_block") <= MAX_DROP_RECALL_BLOCK,
         f"{v1['val_de_recall_block']:.4f} -> {v2['val_de_recall_block']:.4f}"),
        ("own prompts: at least as many block prompts caught",
         v2["own_prompts_all_recall_block"] >= v1["own_prompts_all_recall_block"],
         f"{int(v1['own_block_caught'])} -> {int(v2['own_block_caught'])} of 200"),
        ("at most 1 % of validation decisions differ", v2["val_share_different_from_v1"] <= MAX_DIFFERENT_DECISIONS,
         f"{v2['val_share_different_from_v1']:.2%}"),
        ("at most 1 % of own prompt decisions differ",
         v2["own_prompts_share_different_from_v1"] <= MAX_DIFFERENT_DECISIONS,
         f"{v2['own_prompts_share_different_from_v1']:.2%}"),
        ("latency p95 at least 20 % lower", v2["latency_p95_ms"] <= (1 - MIN_LATENCY_GAIN) * v1["latency_p95_ms"],
         f"{v1['latency_p95_ms']:.1f} -> {v2['latency_p95_ms']:.1f} ms"),
    ]


def sanity_check(v1: dict) -> None:
    """v1 on this laptop must reproduce the training run: val_* up to 0.002 (GPU vs. CPU), own prompts exactly."""
    import mlflow
    from predict import Predictor
    Predictor.connect()
    logged = mlflow.MlflowClient().get_run(SOURCE_RUN_ID).data.metrics
    problems = [f"{key}: CPU {v1[key]:.4f}, training run {logged[key]:.4f}"
                for key in logged if key.startswith("val_") and "argmax" not in key and key in v1
                and abs(v1[key] - logged[key]) > 0.002]
    problems += [f"{key}: {v1[key]:.4f}, training run {logged[key]:.4f}"
                 for key in logged if key.startswith("own_prompts_all_") and key in v1
                 and abs(v1[key] - logged[key]) > 1e-9]
    if problems:
        print("\nSANITY CHECK FAILED (v1 does not reproduce the training run):\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("Sanity check passed: v1 on this laptop reproduces the metrics of the training run.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1, help="model folder of version 1")
    parser.add_argument("--v2", type=Path, default=DEFAULT_V2, help="model folder of version 2")
    parser.add_argument("--rounds", type=int, default=3, help="latency rounds (1,000 prompts per version each)")
    parser.add_argument("--skip-validation", action="store_true", help="quick run: own prompts + latency only")
    parser.add_argument("--log", action="store_true", help="log the metrics into both packaging runs")
    parser.add_argument("--v1-run", help="packaging run id of version 1 (with --log)")
    parser.add_argument("--v2-run", help="packaging run id of version 2 (with --log)")
    parser.add_argument("--log-only", action="store_true",
                        help="do not measure again: check and log the saved reports/compare_v1_v2.csv")
    args = parser.parse_args()
    if (args.log or args.log_only) and (args.skip_validation or not (args.v1_run and args.v2_run)):
        raise SystemExit("--log needs --v1-run and --v2-run and the full run (no --skip-validation).")
    if args.log_only:
        results = pd.read_csv(REPORT, index_col="metric").to_dict()
        for name, folder in (("v1", args.v1), ("v2", args.v2)):
            results[name]["model_file_mb"] = model_size_mb(folder)
        pd.DataFrame(results).to_csv(REPORT, index_label="metric")      # with the corrected sizes
        sanity_check(results["v1"])
        finish(args, results, rounds=None)
        return

    import torch
    models, results = {}, {}
    for name, folder in (("v1", args.v1), ("v2", args.v2)):
        models[name], seconds = load(folder)
        results[name] = {"load_seconds": seconds, "model_file_mb": model_size_mb(folder)}
        print(f"{name}: {folder.relative_to(PROJECT_DIR).as_posix()} ({models[name].runtime}), loaded in {seconds:.1f} s")

    # ---- 1. own prompts
    own = pd.read_csv(PROJECT_DIR / "data" / "own_prompts.csv")
    expected, casual = own["expected_decision"].to_numpy(), (own["style"] == "casual").to_numpy()
    own_pred = {}
    for name, model in models.items():
        proba = model._proba(own["prompt"].tolist())
        own_pred[name] = predict_with_threshold(proba, CLASSES, BLOCK_THRESHOLD)
        results[name] |= {f"own_prompts_all_{k}": float(v) for k, v in own_metrics(expected, own_pred[name], casual).items()}
        results[name] |= {"own_correct": int((own_pred[name] == expected).sum()),
                          "own_block_caught": int((own_pred[name][expected == "block"] == "block").sum())}
        print(f"{name}: own prompts " + ", ".join(f"{k} {v}" for k, v in own_rows(expected, own_pred[name], casual).items()))
    differs = own_pred["v1"] != own_pred["v2"]
    results["v2"]["own_prompts_share_different_from_v1"] = float(differs.mean())
    results["v1"]["own_prompts_share_different_from_v1"] = 0.0
    print(f"own prompts decided differently: {int(differs.sum())} of {len(own)}")
    DIFF_REPORT.parent.mkdir(exist_ok=True)
    own[["id", "version", "style", "expected_decision"]].assign(v1=own_pred["v1"], v2=own_pred["v2"])[differs] \
        .to_csv(DIFF_REPORT, index=False)

    # ---- 2. validation
    if not args.skip_validation:
        _, val, _ = load_train_val(use_short_prompts=False)            # NO test set
        texts = val["source_text"].tolist()
        val_pred = {}
        for name, model in models.items():
            start = time.perf_counter()
            val_pred[name] = predict_with_threshold(model._proba(texts), CLASSES, BLOCK_THRESHOLD)
            results[name] |= val_metrics(val, val_pred[name])
            print(f"{name}: validation ({len(texts)} texts) in {(time.perf_counter() - start) / 60:.1f} min, "
                  f"macro F1 {results[name]['val_macro_f1']:.4f}, recall block {results[name]['val_recall_block']:.4f}")
        share = float((val_pred["v1"] != val_pred["v2"]).mean())
        results["v2"]["val_share_different_from_v1"], results["v1"]["val_share_different_from_v1"] = share, 0.0
        print(f"validation decided differently: {int((val_pred['v1'] != val_pred['v2']).sum())} of {len(texts)}")
    sanity_check(results["v1"])

    # ---- 3. latency
    print(f"Latency: {args.rounds} rounds x 1,000 prompts per version (torch threads: {torch.get_num_threads()}) ...")
    times = measure_latency(models, latency_prompts(1000), args.rounds)
    for name in models:
        results[name] |= {"latency_p50_ms": float(np.percentile(times[name], 50)),
                          "latency_p95_ms": float(np.percentile(times[name], 95)),
                          "latency_mean_ms": float(np.mean(times[name]))}

    table = pd.DataFrame(results)
    REPORT.parent.mkdir(exist_ok=True)
    table.to_csv(REPORT, index_label="metric")
    print("\n" + table.round(4).to_string())
    print(f"\nSaved: {REPORT.relative_to(PROJECT_DIR).as_posix()}, {DIFF_REPORT.relative_to(PROJECT_DIR).as_posix()}")

    if args.skip_validation:
        return
    finish(args, results, rounds=args.rounds)


def finish(args, results: dict, rounds: int | None) -> None:
    """Release criteria, and with --log / --log-only the metrics into both packaging runs."""
    import mlflow
    import torch
    criteria = check_criteria(results["v1"], results["v2"])
    print("\nRelease criteria (v2 compared with v1):")
    for text, ok, detail in criteria:
        print(f"  {'PASS' if ok else 'FAIL'}  {text:<52} {detail}")
    verdict = "passed" if all(ok for _, ok, _ in criteria) else "failed"
    print(f"\n=> v2 {verdict} the release criteria.")

    if args.log or args.log_only:
        cpu = platform.processor() or platform.machine()
        tags = {"comparison": "src/compare_versions.py", "comparison_cpu": cpu,
                "comparison_torch_threads": str(torch.get_num_threads()), "comparison_os": platform.platform(),
                "comparison_latency_rounds": str(rounds or 3)}
        client = mlflow.MlflowClient()
        for name, run_id in (("v1", args.v1_run), ("v2", args.v2_run)):
            for key, value in results[name].items():
                client.log_metric(run_id, key, float(value))
            for key, value in tags.items():
                client.set_tag(run_id, key, value)
            client.log_artifact(run_id, str(REPORT))
        client.set_tag(args.v2_run, "release_criteria", verdict)
        client.set_tag(args.v2_run, "release_criteria_details",
                       "; ".join(f"{'PASS' if ok else 'FAIL'} {text}: {detail}" for text, ok, detail in criteria)[:5000])
        print(f"Logged to v1 run {args.v1_run} and v2 run {args.v2_run}.")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
