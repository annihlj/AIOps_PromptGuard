"""Train the PromptGuard encoder (XLM-RoBERTa + LoRA) as a script. Derived from the notebook.

WHERE THE FINAL MODEL COMES FROM
--------------------------------
The final model was trained with notebooks/train_encoder_lora_colab.ipynb at git commit a9fe2ce
(Google Colab, Tesla T4), MLflow run 722a01b2e847445f81c44a83d37cad97 ("encoder run 2").
This script contains the same training logic, so training and prediction (src/predict.py) are
separated in the code. THE MODEL IS FROZEN: this script is not used to replace it.

    python src/train.py --dry-run     # mini run to test the code: few texts, 1 training step,
                                      # nothing logged to MLflow, output in models/dryrun_*/
    python src/train.py --full        # the full training of run 2 (needs a GPU, ~45 min on a T4);
                                      # logs a NEW run to MLflow, it does not change run 722a01

SAME AS THE NOTEBOOK (run 2, USE_TEMPLATE_PII = True)
-----------------------------------------------------
Data, sample, settings, training, threshold rule, evaluation, saved files and MLflow logging are
those of the notebook chapters 3 to 16. The code is not copied a second time but taken from:
    src/train_utils.py    load_train_val, sample_train (chapters 4, 5), evaluate, harmless_shares,
                          threshold_sweep, choose_threshold (chapter 6), own_metrics, template_rows
                          (chapters 10, 10b): unchanged copies of the notebook code
    src/encoder_utils.py  CLASSES, CONFIG_FILE, LORA_LAYERS, load_tokenizer, load_base_model,
                          load_model, predict_proba, predict_with_threshold
Differences to the notebook (Colab-only parts left out, nothing that changes the model):
see README, section "Training script".
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                        # no window: pictures are only saved to files
import matplotlib.pyplot as plt               # noqa: E402
import numpy as np                            # noqa: E402
import pandas as pd                           # noqa: E402
import peft                                   # noqa: E402
import torch                                  # noqa: E402
import transformers                           # noqa: E402
import yaml                                   # noqa: E402
from peft import LoraConfig, TaskType, get_peft_model                       # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, recall_score  # noqa: E402
from transformers import (DataCollatorWithPadding, EarlyStoppingCallback,   # noqa: E402
                          Trainer, TrainingArguments)

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from data_utils import split_fingerprint                                     # noqa: E402
from encoder_utils import (CLASSES, CONFIG_FILE, LORA_LAYERS, load_base_model,  # noqa: E402
                           load_model, load_tokenizer, predict_proba, predict_with_threshold)
from harmless_data import harmless_fingerprint                               # noqa: E402
from short_prompts import short_prompts_fingerprint                          # noqa: E402
from train_utils import (choose_threshold, evaluate, harmless_shares,       # noqa: E402
                         load_train_val, own_metrics, sample_train, template_rows, threshold_sweep)

# ------------------------------------------------------------------ chapter 3: settings (run 2)
USE_TEMPLATE_PII = True                      # run 2: + short prompts (src/short_prompts.py)
# Own run name, so that a run of this script never gets the name of the notebook runs
# ("xlmr_lora_benign_templates" already exists twice: 722a01 and 00eb10)
RUN_NAME = "xlmr_lora_train_script"
TRAIN_DATA = "train+benign+template_pii"
RUN1_ID = "f71d6ccdedc449e88a91b23e73cf7b34"     # MLflow run of run 1, for the comparison in chapter 14
BASE_MODEL = "FacebookAI/xlm-roberta-base"
BASE_MODEL_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.1
LEARNING_RATE = 2e-4
EPOCHS = 3                    # maximum; early stopping can end earlier
EARLY_STOPPING_PATIENCE = 1   # stop if the validation macro F1 does not improve for 1 epoch
MAX_LENGTH = 128              # tokens per text; longer texts are cut off
BATCH_SIZE = 32
N_PER_CLASS_AND_LANGUAGE = 2500
SEED = 42

EXPECTED_SPLIT_FINGERPRINT = "6afd6a257de1"
EXPECTED_HARMLESS_FINGERPRINT = "32d24c900fd7"
EXPECTED_TEMPLATE_FINGERPRINT = "bb97fd4d3e90"

# Dry run: only checks that the code runs end to end (numbers are meaningless)
DRY_RUN_TRAIN, DRY_RUN_VAL, DRY_RUN_OWN, DRY_RUN_SHORT_VAL, DRY_RUN_LATENCY = 64, 300, 60, 60, 20


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR,
                          capture_output=True, text=True, check=False).stdout.strip()


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="mini run: few texts, 1 step, no MLflow")
    mode.add_argument("--full", action="store_true", help="full training + NEW MLflow run (model is frozen!)")
    args = parser.parse_args()
    dry = args.dry_run
    sys.stdout.reconfigure(encoding="utf-8")

    run_name = f"dryrun_{RUN_NAME}" if dry else RUN_NAME
    model_dir = PROJECT_DIR / "models" / run_name                  # the trained model (not in Git)
    out_dir = PROJECT_DIR / "models" / f"{run_name}_outputs"       # pictures and tables for MLflow
    checkpoint_dir = PROJECT_DIR / "models" / f"{run_name}_checkpoints"
    commit = git_commit()

    # ---- chapter 2: setup
    if torch.cuda.is_available():
        device, device_name = "cuda", f"cuda ({torch.cuda.get_device_name(0)})"
    else:
        device, device_name = "cpu", f"cpu ({platform.processor() or platform.machine()})"
        if not dry:
            print("WARNING: no GPU, training on the CPU takes many hours.")
    print("Device:", device_name, "| git commit:", commit, "| dry run" if dry else "| FULL run")
    print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__}"
          f" | peft {peft.__version__}")

    mlflow = None
    if not dry:
        import os

        import mlflow
        from dotenv import load_dotenv
        load_dotenv(PROJECT_DIR / ".env")
        if not os.getenv("MLFLOW_TRACKING_URI"):
            raise SystemExit("MLFLOW_TRACKING_URI is not set (.env). The full run logs to the shared server.")
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment("promptguard")      # also tests the login: fails here, not after the training

    with open(PROJECT_DIR / "config" / "policy.yaml", encoding="utf-8") as f:
        policy_version = str(yaml.safe_load(f)["version"])
    transformers.set_seed(SEED)      # sets the seed for Python, numpy and torch at once

    # ---- chapter 4: data (the files are built with src/download_data.py, harmless_data.py, short_prompts.py)
    fingerprints = {"split": split_fingerprint(), "harmless": harmless_fingerprint(),
                    "short_prompts": short_prompts_fingerprint()}
    expected_fp = {"split": EXPECTED_SPLIT_FINGERPRINT, "harmless": EXPECTED_HARMLESS_FINGERPRINT,
                   "short_prompts": EXPECTED_TEMPLATE_FINGERPRINT}
    print("Fingerprints:", fingerprints)
    wrong_fp = {k: (v, expected_fp[k]) for k, v in fingerprints.items() if v != expected_fp[k]}
    if wrong_fp:
        raise SystemExit(f"Data differs from the team version (found, expected): {wrong_fp}")

    train, val, template_val = load_train_val(use_short_prompts=USE_TEMPLATE_PII)   # no test set
    own = pd.read_csv(PROJECT_DIR / "data" / "own_prompts.csv")     # ONLY for evaluation

    # ---- chapter 5: training sample
    train_sample = sample_train(train, N_PER_CLASS_AND_LANGUAGE, SEED, use_short_prompts=USE_TEMPLATE_PII)
    n_harmless_train = int((train_sample["origin"] == "harmless").sum())
    n_template_train = train_sample.loc[train_sample["origin"] == "template_pii", "decision"].value_counts().to_dict()
    del train
    gc.collect()
    print(f"Training texts: {len(train_sample):,} (of which harmless: {n_harmless_train:,}, "
          f"short template prompts: {sum(n_template_train.values()):,})")

    if dry:
        # small parts of every table, so the whole script runs in a few minutes on a laptop
        train_sample = train_sample.head(DRY_RUN_TRAIN)
        val = val.sample(DRY_RUN_VAL, random_state=SEED).reset_index(drop=True)
        own = own.groupby("expected_decision").head(DRY_RUN_OWN // 3).reset_index(drop=True)
        template_val = template_val.sample(DRY_RUN_SHORT_VAL, random_state=SEED).reset_index(drop=True)
        print(f"DRY RUN: {len(train_sample)} train, {len(val)} validation, {len(own)} own, "
              f"{len(template_val)} short validation texts")

    is_pii = (val["origin"] == "ai4privacy").to_numpy()
    is_harmless = ~is_pii
    is_de = (val["language"] == "de").to_numpy()

    # ---- chapter 7: model with LoRA
    tokenizer = load_tokenizer(BASE_MODEL, revision=BASE_MODEL_REVISION)
    label2id = {c: i for i, c in enumerate(CLASSES)}      # allow = 0, warn = 1, block = 2

    class PromptDataset(torch.utils.data.Dataset):
        """Texts -> token numbers (done once at the start) + the label as a number."""

        def __init__(self, texts, decisions):
            self.encodings = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH)
            self.labels = [label2id[d] for d in decisions]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {key: values[i] for key, values in self.encodings.items()}
            item["labels"] = self.labels[i]
            return item

    train_ds = PromptDataset(train_sample["source_text"], train_sample["decision"])
    val_ds = PromptDataset(val["source_text"], val["decision"])
    cut_off = np.mean([len(ids) >= MAX_LENGTH for ids in train_ds.encodings["input_ids"]])
    print(f"Train texts longer than {MAX_LENGTH} tokens (cut off): {cut_off:.1%}")

    base_model = load_base_model(BASE_MODEL, BASE_MODEL_REVISION, CLASSES)   # same call as the notebook
    lora_config = LoraConfig(task_type=TaskType.SEQ_CLS, r=LORA_R, lora_alpha=LORA_ALPHA,
                             lora_dropout=LORA_DROPOUT, **LORA_LAYERS[BASE_MODEL])
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ---- chapter 8: training
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return {"macro_f1": f1_score(labels, logits.argmax(axis=1), average="macro")}

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=EPOCHS,
        max_steps=1 if dry else -1,        # dry run: exactly one training step
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=128,
        warmup_steps=0.06,                 # a number < 1 = share of all steps
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=(device == "cuda"),
        logging_steps=100,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)])
    start = time.perf_counter()
    trainer.train()
    train_minutes = (time.perf_counter() - start) / 60
    epochs_trained = float(trainer.state.epoch)
    history = pd.DataFrame([h for h in trainer.state.log_history if "eval_macro_f1" in h])
    history = history[["epoch", "eval_macro_f1", "eval_loss"]].round(4)
    print(history.to_string(index=False))
    print(f"Training took {train_minutes:.1f} min, {epochs_trained:g} epochs.")

    # ---- chapter 9: validation and block threshold
    model.eval()
    val_proba = predict_proba(model, tokenizer, val["source_text"].tolist(), MAX_LENGTH, batch_size=128)
    sweep = threshold_sweep(val_proba, CLASSES, val["decision"], np.ones(len(val), dtype=bool))
    block_threshold, threshold_reason = choose_threshold(sweep)
    val_pred = predict_with_threshold(val_proba, CLASSES, block_threshold)
    val_pred_argmax = predict_with_threshold(val_proba, CLASSES, None)

    def val_metrics(pred):
        m = evaluate(val["decision"], pred)
        m["harmless_to_block"] = float((pred[is_harmless] == "block").mean())
        m["harmless_to_warn"] = float((pred[is_harmless] == "warn").mean())
        m["de_recall_block"] = recall_score(val["decision"][is_de], pred[is_de], labels=["block"], average="macro",
                                            zero_division=0)
        return m

    metrics_val, metrics_val_argmax = val_metrics(val_pred), val_metrics(val_pred_argmax)
    print(f"Chosen threshold: {block_threshold} ({threshold_reason})")
    print(pd.DataFrame({f"threshold {block_threshold}": metrics_val, "argmax": metrics_val_argmax}).round(4))

    # ---- chapter 10: own prompts (evaluation only), as in the current notebook: v1 / v2 / all
    own_proba = predict_proba(model, tokenizer, own["prompt"].tolist(), MAX_LENGTH)
    own_pred_all = predict_with_threshold(own_proba, CLASSES, block_threshold)
    expected_all = own["expected_decision"].to_numpy()
    casual_all = (own["style"] == "casual").to_numpy()
    own_version = own["version"].to_numpy() if "version" in own.columns else np.full(len(own), "v1")
    own_subsets = {"v1": own_version == "v1", "v2": own_version == "v2", "all": np.ones(len(own), dtype=bool)}
    own_subsets = {name: mask for name, mask in own_subsets.items() if mask.any()}
    metrics_own_by_version = {name: own_metrics(expected_all[m], own_pred_all[m], casual_all[m])
                              for name, m in own_subsets.items()}
    metrics_own = metrics_own_by_version["v1"]       # = own_prompts_* in MLflow, comparable with runs 1 and 2
    print(pd.DataFrame(metrics_own_by_version).round(3))
    is_v1 = own_subsets["v1"]
    own_pred, expected, casual = own_pred_all[is_v1], expected_all[is_v1], casual_all[is_v1]

    out_dir.mkdir(parents=True, exist_ok=True)
    wrong = own.assign(predicted=own_pred_all, p_allow=own_proba[:, 0].round(3), p_warn=own_proba[:, 1].round(3),
                       p_block=own_proba[:, 2].round(3))
    wrong = wrong[wrong["predicted"] != wrong["expected_decision"]]
    wrong.to_csv(out_dir / "own_prompts_wrong.csv", index=False)
    print(f"Wrong own prompts: {len(wrong)} of {len(own)}")

    # ---- chapter 10b: short-prompt validation
    template_y = template_val["decision"].to_numpy()
    template_proba = predict_proba(model, tokenizer, template_val["source_text"].tolist(), MAX_LENGTH, batch_size=128)
    template_pred = predict_with_threshold(template_proba, CLASSES, block_threshold)
    metrics_template = evaluate(template_y, template_pred)
    metrics_template["accuracy"] = float((template_pred == template_y).mean())
    metrics_template["warn_to_allow"] = float((template_pred[template_y == "warn"] == "allow").mean())
    print(pd.Series(template_rows(template_pred, template_y)).to_string())

    # ---- chapter 11: confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ConfusionMatrixDisplay.from_predictions(val["decision"], val_pred, labels=CLASSES, ax=axes[0],
                                            cmap="Blues", colorbar=False, values_format=",d")
    axes[0].set_title(f"Validation ({len(val):,} texts)")
    ConfusionMatrixDisplay.from_predictions(expected, own_pred, labels=CLASSES, ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title(f"Our German prompts (v1, {len(expected)})")
    ConfusionMatrixDisplay.from_predictions(template_y, template_pred, labels=CLASSES, ax=axes[2],
                                            cmap="Blues", colorbar=False)
    axes[2].set_title(f"Short-prompt validation ({len(template_val)})")
    for ax in axes:
        ax.set_xlabel("predicted")
        ax.set_ylabel("correct")
    fig.suptitle(f"{run_name}, block threshold {block_threshold}")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---- chapter 12: save the model (adapter + tokenizer + promptguard_config.json)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    model_config = {
        "base_model": BASE_MODEL,
        "base_model_revision": BASE_MODEL_REVISION,
        "classes": CLASSES,
        "max_length": MAX_LENGTH,
        "block_threshold": block_threshold,
        "split_fingerprint": fingerprints["split"],
        "harmless_fingerprint": fingerprints["harmless"],
        "policy_version": policy_version,
        "git_commit": commit,
    }
    (model_dir / CONFIG_FILE).write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    print(f"Saved to {model_dir}:", sorted(f.name for f in model_dir.iterdir()))

    # ---- chapter 13: reload the saved model on the CPU, same decisions?, response time
    cpu_model, cpu_tokenizer, cpu_cfg = load_model(model_dir, device="cpu", merge=True)
    reloaded_pred = predict_with_threshold(predict_proba(cpu_model, cpu_tokenizer, own["prompt"].tolist(), MAX_LENGTH),
                                           CLASSES, cpu_cfg["block_threshold"])
    n_same = int((reloaded_pred == own_pred_all).sum())
    print(f"Reloaded model: {n_same} of {len(own)} own prompts with the same decision")

    n_latency = DRY_RUN_LATENCY if dry else 1000
    latency_sample = val["source_text"].sample(n_latency, random_state=SEED).tolist()

    def classify(prompt):
        proba = predict_proba(cpu_model, cpu_tokenizer, [prompt], MAX_LENGTH, batch_size=1)
        return predict_with_threshold(proba, CLASSES, block_threshold)[0]

    for prompt in latency_sample[:20]:     # warm-up, not counted
        classify(prompt)
    times = []
    for prompt in latency_sample:
        start = time.perf_counter()
        classify(prompt)
        times.append((time.perf_counter() - start) * 1000)
    cpu_p50, cpu_p95 = float(np.percentile(times, 50)), float(np.percentile(times, 95))
    print(f"CPU ({torch.get_num_threads()} threads): p50 = {cpu_p50:.1f} ms, p95 = {cpu_p95:.1f} ms")
    del cpu_model
    gc.collect()

    # ---- chapter 14: comparison table
    def count(mask_pred, mask_total):
        return f"{int(mask_pred.sum())} of {int(mask_total.sum())}"

    pii = evaluate(val["decision"][is_pii], val_pred[is_pii])
    h = harmless_shares(val_pred[is_harmless])
    own_block = expected == "block"
    encoder_column = {
        "block threshold": block_threshold,
        "ai4privacy recall block": round(pii["recall_block"], 3),
        "ai4privacy recall block (de)": round(recall_score(val["decision"][is_pii & is_de], val_pred[is_pii & is_de],
                                                           labels=["block"], average="macro", zero_division=0), 3),
        "ai4privacy macro F1": round(pii["macro_f1"], 3),
        "ai4privacy allow texts blocked": round(pii["false_block_allow"], 3),
        "real harmless prompts allowed": f"{h['harmless -> allow']:.1%}",
        "real harmless prompts blocked": f"{h['harmless -> block']:.1%}",
        "own prompts correct": count(own_pred == expected, expected == expected),
        "own: block prompts caught": count(own_pred[own_block] == "block", own_block),
        "own: casual block prompts caught": count(own_pred[own_block & casual] == "block", own_block & casual),
        "own: harmless prompts blocked": count(own_pred[expected == "allow"] == "block", expected == "allow"),
        "own: warn prompts let through (allow)": count(own_pred[expected == "warn"] == "allow", expected == "warn"),
        "response time p95 (ms)": f"{cpu_p95:.1f} (CPU)",
    }
    encoder_column.update(template_rows(template_pred, template_y))
    reports_dir = PROJECT_DIR / "reports"
    svm = pd.read_csv(reports_dir / "model_comparison_m2.csv", index_col=0)["SVM + harmless"].astype(str)
    svm["response time p95 (ms)"] += " (laptop)"
    svm_short = pd.read_csv(reports_dir / "short_prompts_before_after.csv", index_col=0)[
        "SVM + short prompts (after)"].astype(str)
    svm_short["response time p95 (ms)"] += " (laptop)"
    if mlflow is not None:
        # encoder run 1: its comparison table and its model, both from MLflow (by run id)
        run1_dir = Path(mlflow.artifacts.download_artifacts(run_id=RUN1_ID,
                                                            dst_path=str(model_dir.parent / "run1_from_mlflow")))
        run1 = pd.read_csv(run1_dir / "model_comparison_encoder.csv", index_col=0)[
            "Encoder (XLM-R + LoRA) + harmless"].astype(str)
        run1_model, run1_tokenizer, run1_cfg = load_model(run1_dir / "model", device=device, merge=True)
        run1_pred = predict_with_threshold(
            predict_proba(run1_model, run1_tokenizer, template_val["source_text"].tolist(), run1_cfg["max_length"]),
            CLASSES, run1_cfg["block_threshold"])
        run1 = pd.concat([run1, pd.Series(template_rows(run1_pred, template_y))])
        del run1_model
        gc.collect()
    else:
        run1 = pd.Series(dtype=str)      # dry run: no MLflow, so no run 1 column
    comparison = pd.DataFrame({
        "SVM + harmless": svm,
        "SVM + short prompts": svm_short,
        "Encoder run 1 (+ harmless)": run1,
        "Encoder run 2 (+ harmless + short prompts)": pd.Series(encoder_column).astype(str),
    })
    template_keys = list(template_rows(template_pred, template_y))
    base_keys = [k for k in encoder_column if k not in template_keys]
    comparison = comparison.reindex(base_keys[:7] + template_keys + base_keys[7:13]).fillna("n/a")
    comparison.to_csv(out_dir / "model_comparison_encoder.csv")
    sweep.to_csv(out_dir / "threshold_sweep.csv", index=False)
    with pd.option_context("display.max_colwidth", 30, "display.width", 200):
        print(comparison)

    # ---- chapter 15: MLflow (not in the dry run)
    params = {
        "model": "encoder_lora",
        "base_model": BASE_MODEL,
        "base_model_revision": BASE_MODEL_REVISION,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "lora_target_modules": ",".join(LORA_LAYERS[BASE_MODEL]["target_modules"]),
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "train_size": len(train_sample),
        "n_per_class_and_language": N_PER_CLASS_AND_LANGUAGE,
        "n_harmless_train": n_harmless_train,
        "train_data": TRAIN_DATA,
        "device": device_name,
        "seed": SEED,
        "block_threshold": "argmax" if block_threshold is None else block_threshold,
        "threshold_reason": threshold_reason,
        "split_fingerprint": fingerprints["split"],
        "harmless_fingerprint": fingerprints["harmless"],
        "policy_version": policy_version,
        "git_commit": commit,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "short_prompts_fingerprint": fingerprints["short_prompts"],
        "n_short_train": sum(n_template_train.values()),
        **{f"n_short_train_{c}": n_template_train.get(c, 0) for c in CLASSES},
        "compared_with_run_id": RUN1_ID,
    }
    metrics = {
        **{f"val_{k}": v for k, v in metrics_val.items()},
        **{f"val_argmax_{k}": v for k, v in metrics_val_argmax.items()},
        **{f"own_prompts_{k}": v for k, v in metrics_own.items()},                 # v1, as in runs 1 and 2
        **{f"own_prompts_{name}_{k}": v for name, m in metrics_own_by_version.items() for k, v in m.items()},
        **{f"short_val_{k}": v for k, v in metrics_template.items()},
        # same metric names as the notebook ("colab_cpu_..."), measured on the CPU of this machine
        "colab_cpu_latency_p50_ms": cpu_p50,
        "colab_cpu_latency_p95_ms": cpu_p95,
        "epochs_trained": epochs_trained,
        "train_minutes": train_minutes,
        "trainable_params": n_trainable,
        "train_cut_off_share": float(cut_off),
    }
    artifacts = ["confusion_matrix.png", "own_prompts_wrong.csv", "threshold_sweep.csv", "model_comparison_encoder.csv"]
    if dry:
        print(f"\nDRY RUN finished: {len(params)} params and {len(metrics)} metrics would be logged "
              f"(nothing sent to MLflow). Outputs: {model_dir.relative_to(PROJECT_DIR)}, "
              f"{out_dir.relative_to(PROJECT_DIR)}")
        return

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"milestone": "M2", "experiment_part": "C_encoder_lora", "candidate": "true",
                         "trained_with": "src/train.py"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for _, row in history.iterrows():            # learning curve: validation macro F1 per epoch
            mlflow.log_metric("epoch_val_macro_f1", row["eval_macro_f1"], step=int(round(row["epoch"])))
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        for name in artifacts:
            mlflow.log_artifact(str(out_dir / name))
        run_id = run.info.run_id
    print("Logged to MLflow, run id:", run_id)

    # ---- chapter 16: did the model really arrive in MLflow?
    client = mlflow.MlflowClient()
    remote_files = sorted(Path(f.path).name for f in client.list_artifacts(run_id, "model"))
    missing = sorted({f.name for f in model_dir.iterdir()} - set(remote_files))
    if missing:
        raise SystemExit(f"Missing in MLflow: {missing}")
    with tempfile.TemporaryDirectory() as tmp:
        downloaded = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model/adapter_model.safetensors",
                                                         dst_path=tmp)
        if sha256(downloaded) != sha256(model_dir / "adapter_model.safetensors"):
            raise SystemExit("The adapter in MLflow is different from the local one.")
    print(f"OK: all model files are in MLflow, the adapter is identical (run id {run_id})")


if __name__ == "__main__":
    main()
