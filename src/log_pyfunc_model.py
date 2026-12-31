"""Log the final model as an MLflow pyfunc model with a fixed input / output schema (one-off).

Run from the project folder (venv active, .env filled in):
    python src/log_pyfunc_model.py                        # version 1: PyTorch (done once, Dec 2026)
    python src/log_pyfunc_model.py --variant onnx_int8    # version 2: same model on ONNX Runtime, int8
    python src/log_pyfunc_model.py --variant onnx_int8 --build-only   # only build models/promptguard_v2_onnx_int8

What it does:
1. downloads the adapter folder model/ of the final training run, BY RUN ID (never by run name:
   two runs share the name xlmr_lora_benign_templates)
2. checks that promptguard_config.json matches the wrapper (threshold 0.5, max_length 128) and
   that its fingerprints / policy version match the parameters of the training run
3. starts a NEW run in the experiment "promptguard" and logs the wrapper (src/promptguard_model.py)
   with the MLflow signature, the pinned packages of requirements-inference.txt and the tags
   source_run_id, git_commit, policy_version and the data fingerprints

With --variant onnx_int8, between steps 2 and 3 the model is exported to ONNX and quantized to int8
(src/onnx_utils.py) into models/promptguard_v2_onnx_int8/: the adapter folder + model_int8.onnx +
promptguard_config.json with "runtime": "onnx", "onnx_file", "inference_quantization": "int8_dynamic".
The trained weights are not changed and nothing is trained again.

It does NOT train, does NOT change the training run, does NOT register the model and does NOT
evaluate the test set. Registering (alias "champion") is a separate, deliberate step.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
# --variant: run name, local folder and config entries of each model variant
VARIANTS = {
    "torch": {"run_name": RUN_NAME, "dir": None, "config": {}},
    "onnx_int8": {"run_name": "promptguard_v2_onnx_int8_pyfunc",
                  "dir": PROJECT_DIR / "models" / "promptguard_v2_onnx_int8",
                  "config": {"runtime": "onnx", "onnx_file": "model_int8.onnx",
                             "inference_quantization": "int8_dynamic"}},
}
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


def build_onnx_int8(adapter: Path, out_dir: Path, config: dict) -> Path:
    """Adapter folder -> out_dir with model_int8.onnx and the extended promptguard_config.json."""
    from onnx_utils import ONNX_FILE, export_onnx, quantize_int8

    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(adapter, out_dir)
    print("Exporting to ONNX (float32) ...")
    export_onnx(adapter, out_dir / ONNX_FILE)
    print("Quantizing to int8 ...")
    quantize_int8(out_dir / ONNX_FILE, out_dir / config["onnx_file"])
    for path in out_dir.glob(f"{ONNX_FILE}*"):          # the float32 file is only an intermediate step
        path.unlink()
    cfg_path = out_dir / "promptguard_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) | config
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    size_mb = (out_dir / config["onnx_file"]).stat().st_size / 2**20
    print(f"Built {out_dir.relative_to(PROJECT_DIR).as_posix()} ({config['onnx_file']}: {size_mb:.0f} MB)")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true",
                        help="log again although a packaging run for the source run already exists")
    parser.add_argument("--variant", choices=list(VARIANTS), default="torch",
                        help="torch = version 1 (default), onnx_int8 = version 2")
    parser.add_argument("--build-only", action="store_true",
                        help="only build the local folder of the variant (for compare_versions.py), log nothing")
    parser.add_argument("--rebuild", action="store_true", help="build the folder again although it exists")
    args = parser.parse_args()
    if args.build_only and VARIANTS[args.variant]["dir"] is None:
        raise SystemExit("--build-only needs a variant with its own folder (e.g. onnx_int8).")
    variant = VARIANTS[args.variant]
    # MLflow prints an emoji at the end of a run; the Windows console (cp1252) cannot show it
    sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv(PROJECT_DIR / ".env")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = mlflow.MlflowClient()

    # ---- 1. the training run, by run id
    source = client.get_run(SOURCE_RUN_ID)
    print(f"Source run: {source.info.run_name} ({SOURCE_RUN_ID}), started by {source.data.tags.get('mlflow.user')}")
    experiment = mlflow.set_experiment(EXPERIMENT)
    filter_string = f"tags.source_run_id = '{SOURCE_RUN_ID}'"
    if args.variant != "torch":
        filter_string += f" and tags.model_variant = '{args.variant}'"
    existing = client.search_runs([experiment.experiment_id], filter_string=filter_string)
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

    # ---- 2b. version 2: export + int8 (the adapter weights are not changed)
    model_dir = adapter
    if variant["dir"] is not None:
        if variant["dir"].exists() and not args.rebuild:
            # the folder that src/compare_versions.py measured is logged, not a new build
            print(f"Using the existing folder {variant['dir'].relative_to(PROJECT_DIR).as_posix()} "
                  "(--rebuild to build it again)")
            model_dir = variant["dir"]
        else:
            model_dir = build_onnx_int8(adapter, variant["dir"], variant["config"])
        check_config(json.loads((model_dir / "promptguard_config.json").read_text(encoding="utf-8")))
        if args.build_only:
            return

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
    if args.variant != "torch":
        tags |= {"model_variant": args.variant, "runtime": variant["config"]["runtime"],
                 "inference_quantization": variant["config"]["inference_quantization"],
                 "candidate": "true"}                    # a candidate for a new model version
    code_paths = [str(PROJECT_DIR / "src" / name)
                  for name in ("promptguard_model.py", "encoder_utils.py", "onnx_utils.py")]
    with mlflow.start_run(run_name=variant["run_name"], tags=tags) as run:
        mlflow.log_params({"base_model": cfg["base_model"], "base_model_revision": cfg["base_model_revision"],
                           "block_threshold": cfg["block_threshold"], "max_length": cfg["max_length"],
                           "classes": ",".join(cfg["classes"])})
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=PromptGuardModel(),
            artifacts={ADAPTER_ARTIFACT: str(model_dir)},
            code_paths=code_paths,
            signature=SIGNATURE,
            input_example=pd.DataFrame({INPUT_COLUMN: ["Fasse das Protokoll in fünf Stichpunkten zusammen."]}),
            pip_requirements=pip_requirements(),
        )
    print(f"\nLogged run {variant['run_name']}: {run.info.run_id}")
    print(f"Model URI: {info.model_uri}")
    print("Not registered. Next: python src/verify_pyfunc_model.py --run-id", run.info.run_id)


if __name__ == "__main__":
    main()
