"""PromptGuard on ONNX Runtime, optionally quantized to int8 (model version 2). No training.

WHY THIS FILE EXISTS
--------------------
Version 1 runs the encoder (XLM-RoBERTa + LoRA) with PyTorch on the CPU. Version 2 is the SAME trained
model, only converted and made smaller, so that it answers faster:
    1. export_onnx()    base model + LoRA adapter (merged, like version 1) -> model.onnx (float32)
    2. quantize_int8()  model.onnx -> model_int8.onnx: weights of the large matrix multiplications are
                        stored as 8-bit integers instead of 32-bit floats ("dynamic quantization": the
                        inputs of each layer are converted to int8 on the fly, per prompt)
    3. OnnxEncoder      loads the .onnx file with ONNX Runtime and returns the same probabilities as
                        encoder_utils.predict_proba (allow, warn, block)

WHY NOT TORCH INT8
------------------
torch.ao.quantization.quantize_dynamic was tried first: on Windows torch only has the "onednn" int8
backend, and with it the model was slower than float32 AND changed about half of the decisions on our
own prompts. ONNX Runtime's int8 kernels work on every operating system.

WHICH LAYERS ARE QUANTIZED
--------------------------
Only MatMul nodes of the encoder: the query / key / value projections and the first layer of every
feed-forward block (4 of the 6 matrices per transformer layer). NOT quantized (stay float32):
    - the classification head ("classifier"): small, and it directly gives the decision
    - the output layer of every feed-forward block (FFN output, 12 layers): its inputs have a few very
      large values (outliers, typical for XLM-R), which 8 bits cannot represent well
    - the output layer of every attention block (12 layers): same reason, smaller effect
    - the embeddings (Gather): a lookup table, not a matrix multiplication
ONE PROMPT AT A TIME
--------------------
Dynamic int8 computes the scale of each layer's input from the whole input tensor. In a batch, the other
prompts and their padding change that scale, so the same prompt can get a different decision depending on
its neighbours (15 of 600 own prompts in a test). The API always checks one prompt per request, so
OnnxEncoder computes a quantized model one prompt at a time, also in evaluations: then every prompt gets
exactly the decision it gets in the API.

The choice of layers was made on 3,000 texts of the VALIDATION set (random_state 7, in batches of 64),
never on the test set:
    quantized all but the head                 74 of 3,000 decisions differ from float32, recall block 0.973
    + FFN output kept float32                  19 differ, recall block 0.982
    + attention output kept float32 (chosen)   19 differ, recall block 0.987   (float32: 0.990)

    from onnx_utils import OnnxEncoder
    model = OnnxEncoder("models/promptguard_v2_onnx_int8")
    proba = model.predict_proba(["Fasse den Text zusammen"], max_length=128)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CONFIG_FILE = "promptguard_config.json"
ONNX_FILE = "model.onnx"            # float32 export (intermediate step, not logged)
ONNX_INT8_FILE = "model_int8.onnx"  # the file of version 2
OPSET = 17
INPUT_NAMES = ["input_ids", "attention_mask"]


# ---------------------------------------------------------------- 1. export
def export_onnx(adapter_dir: str | Path, onnx_path: str | Path) -> Path:
    """Export base model + LoRA adapter (merged, exactly like version 1 loads it) to ONNX float32."""
    import torch
    from encoder_utils import load_model

    model, tokenizer, _ = load_model(adapter_dir, device="cpu", merge=True)
    model.config.return_dict = False          # the export needs a plain tuple as output
    example = tokenizer(["Fasse das Protokoll zusammen."], return_tensors="pt")
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (example["input_ids"], example["attention_mask"]), str(onnx_path),
                          input_names=INPUT_NAMES, output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "tokens"},
                                        "attention_mask": {0: "batch", 1: "tokens"},
                                        "logits": {0: "batch"}},
                          opset_version=OPSET, dynamo=False)
    return onnx_path


# ---------------------------------------------------------------- 2. quantization
def float_nodes(onnx_path: str | Path) -> list[str]:
    """MatMul / Gemm nodes that stay float32: classification head + FFN output + attention output."""
    import onnx

    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    matmuls = [n.name for n in graph.node if n.op_type in ("MatMul", "Gemm")]
    head = [n for n in matmuls if "/classifier/" in n]
    ffn_out = [n for n in matmuls if "/output/dense/" in n and "/attention/" not in n]
    attention_out = [n for n in matmuls if "/attention/output/dense/" in n]
    # XLM-R base: 2 layers in the head, 12 transformer layers. Anything else = a different export.
    if len(head) != 2 or len(ffn_out) != 12 or len(attention_out) != 12:
        raise ValueError(f"Unexpected ONNX graph: {len(head)} head, {len(ffn_out)} FFN output, "
                         f"{len(attention_out)} attention output nodes")
    return head + ffn_out + attention_out


def quantize_int8(onnx_path: str | Path, int8_path: str | Path) -> Path:
    """Dynamic int8 quantization of model.onnx (signed int8 weights, one scale per output channel)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul"], nodes_to_exclude=float_nodes(onnx_path))
    return Path(int8_path)


# ---------------------------------------------------------------- 3. prediction
class OnnxEncoder:
    """The exported model on ONNX Runtime (CPU). Same probabilities API as encoder_utils.predict_proba."""

    def __init__(self, model_dir: str | Path, onnx_file: str | None = None):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        path = model_dir / (onnx_file or self.cfg["onnx_file"])
        # int8: one prompt at a time, see "ONE PROMPT AT A TIME" above
        self.one_at_a_time = self.cfg.get("inference_quantization") is not None or "int8" in path.name
        options = ort.SessionOptions()
        options.log_severity_level = 3          # only errors (the quantized graph gives harmless warnings)
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def predict_proba(self, texts: list[str], max_length: int = 128, batch_size: int = 64) -> np.ndarray:
        """Probabilities for every text and class, shape (number of texts, 3), order allow, warn, block."""
        if self.one_at_a_time:
            batch_size = 1
        out = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer(list(texts[start:start + batch_size]), padding=True, truncation=True,
                                 max_length=max_length, return_tensors="np")
            logits = self.session.run(["logits"], {name: enc[name].astype(np.int64) for name in INPUT_NAMES})[0]
            logits = logits.astype(np.float32)                            # float32, like torch.softmax in v1
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))     # softmax, numerically stable
            out.append(exp / exp.sum(axis=1, keepdims=True))
        return np.concatenate(out)
