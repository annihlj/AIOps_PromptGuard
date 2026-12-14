"""PromptGuard as an MLflow pyfunc model: one prompt in, one decision out.

WHAT THIS FILE IS
-----------------
The final model (encoder run 2, MLflow run 722a01b2e847445f81c44a83d37cad97) was trained in
notebooks/train_encoder_lora_colab.ipynb and saved as a LoRA adapter folder (adapter weights,
tokenizer, promptguard_config.json). This file wraps that folder so that it can be:
  - logged and registered in MLflow with a fixed input / output schema (src/log_pyfunc_model.py)
  - loaded and used for predictions only, without any training code (src/predict.py)

The model itself is NOT changed: loading and the decision rule are the same functions that
the training notebook and the evaluation scripts use (src/encoder_utils.py):
    load_model             base model xlm-roberta-base at the fixed revision + LoRA adapter
    predict_proba          probabilities for allow / warn / block (max_length = 128 tokens)
    predict_with_threshold block if p(block) >= 0.5, otherwise the more likely of allow / warn

SCHEMA
------
Input  (one row per prompt):  {"prompt": str}
Output (one row per prompt):  {"decision": "allow" | "warn" | "block",
                               "confidence": float,   probability of the chosen decision (0 to 1)
                               "latency_ms": float}   time for this prompt (tokenize + model + rule)

NETWORK
-------
The base model xlm-roberta-base (about 1 GB) is not part of the adapter folder. On first use it is
downloaded from Hugging Face at the revision in promptguard_config.json and then cached.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlflow.pyfunc
import pandas as pd

# encoder_utils.py lies next to this file (src/). When MLflow loads the logged model, both files
# are copied into the model's code/ folder and put on the Python path (code_paths).
from encoder_utils import CONFIG_FILE, load_model, predict_proba, predict_with_threshold

# The values of the final model. They are fixed here on purpose: if a different adapter folder
# with other settings is loaded by mistake, the wrapper refuses to start instead of silently
# giving other decisions.
BLOCK_THRESHOLD = 0.5
MAX_LENGTH = 128
CLASSES = ["allow", "warn", "block"]
INPUT_COLUMN = "prompt"
OUTPUT_COLUMNS = ["decision", "confidence", "latency_ms"]
ADAPTER_ARTIFACT = "adapter"   # name of the adapter folder inside the logged MLflow model


def check_config(cfg: dict) -> None:
    """Stop if promptguard_config.json does not match the values fixed in this wrapper."""
    expected = {"block_threshold": BLOCK_THRESHOLD, "max_length": MAX_LENGTH, "classes": CLASSES}
    wrong = {key: (cfg.get(key), value) for key, value in expected.items() if cfg.get(key) != value}
    if wrong:
        raise ValueError(f"promptguard_config.json does not match the wrapper (found, expected): {wrong}")


class PromptGuardModel(mlflow.pyfunc.PythonModel):
    """Encoder (XLM-RoBERTa + LoRA) that returns allow / warn / block for every prompt."""

    # ---------------------------------------------------------------- loading
    def load_context(self, context) -> None:
        """Called by MLflow when the logged / registered model is loaded."""
        self.load_from_dir(context.artifacts[ADAPTER_ARTIFACT])

    def load_from_dir(self, adapter_dir: str | Path) -> "PromptGuardModel":
        """Load directly from an adapter folder (fallback without MLflow, see src/predict.py)."""
        adapter_dir = Path(adapter_dir)
        check_config(json.loads((adapter_dir / CONFIG_FILE).read_text(encoding="utf-8")))
        # merge=True: the same setting as src/evaluate_own_prompts.py and src/measure_latency.py
        self.model, self.tokenizer, self.cfg = load_model(adapter_dir, device="cpu", merge=True)
        return self

    # ---------------------------------------------------------------- prediction
    def predict(self, context, model_input, params=None) -> pd.DataFrame:
        """model_input: DataFrame with a column "prompt" (MLflow passes it like this).

        For direct use, a dict {"prompt": "..."}, a list of such dicts or a list of strings
        also works.
        """
        prompts = self._to_prompts(model_input)
        rows = [self.predict_one(prompt) for prompt in prompts]
        return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

    def predict_one(self, prompt: str) -> dict:
        """Decision for ONE prompt, with the time it took."""
        start = time.perf_counter()
        proba = predict_proba(self.model, self.tokenizer, [prompt], MAX_LENGTH)
        decision = str(predict_with_threshold(proba, CLASSES, BLOCK_THRESHOLD)[0])
        latency_ms = (time.perf_counter() - start) * 1000
        return {"decision": decision,
                "confidence": float(proba[0, CLASSES.index(decision)]),
                "latency_ms": float(latency_ms)}

    @staticmethod
    def _to_prompts(model_input) -> list[str]:
        if isinstance(model_input, pd.DataFrame):
            if INPUT_COLUMN not in model_input.columns:
                raise ValueError(f'Input needs a column "{INPUT_COLUMN}", got {list(model_input.columns)}')
            prompts = model_input[INPUT_COLUMN].tolist()
        elif isinstance(model_input, dict):
            prompts = [model_input[INPUT_COLUMN]]
        else:
            prompts = [item[INPUT_COLUMN] if isinstance(item, dict) else item for item in model_input]
        for prompt in prompts:
            if not isinstance(prompt, str):
                raise TypeError(f'"{INPUT_COLUMN}" must be a string, got {type(prompt).__name__}')
        return prompts
