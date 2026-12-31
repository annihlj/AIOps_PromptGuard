"""Checks of promptguard_config.json by the wrapper (src/promptguard_model.py). No model is loaded.

Run from the project folder:  python -m pytest tests/test_model_config.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from promptguard_model import check_config  # noqa: E402

V1 = {"block_threshold": 0.5, "max_length": 128, "classes": ["allow", "warn", "block"]}
V2 = V1 | {"runtime": "onnx", "onnx_file": "model_int8.onnx", "inference_quantization": "int8_dynamic"}


@pytest.mark.parametrize("cfg", [V1, V2, V1 | {"runtime": "torch"}, V2 | {"inference_quantization": None}],
                         ids=["v1", "v2", "torch-explicit", "onnx-float32"])
def test_valid_configs(cfg):
    check_config(cfg)


@pytest.mark.parametrize("cfg", [
    V1 | {"block_threshold": 0.4},                       # other decision rule than the wrapper
    V1 | {"max_length": 256},
    V1 | {"runtime": "tensorrt"},                        # unknown runtime
    V1 | {"inference_quantization": "int8_dynamic"},     # int8 only with ONNX
    V2 | {"inference_quantization": "int4"},             # unknown quantization
    {k: v for k, v in V2.items() if k != "onnx_file"},   # ONNX without a file
], ids=["threshold", "max-length", "runtime", "torch-int8", "int4", "no-onnx-file"])
def test_invalid_configs(cfg):
    with pytest.raises(ValueError):
        check_config(cfg)
