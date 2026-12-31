"""Collects everything the Gradio Space needs into build/gradio_space/ (run from the project folder).

    python deploy/gradio_space/build_space.py

Then upload the CONTENT of build/gradio_space/ to the Space (see deploy/gradio_space/HOSTING.md).
Only the files the running app needs are copied: no data, no notebooks, no models, no .env.
"""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = PROJECT_DIR / "build" / "gradio_space"

# repository file -> name on the Space
FILES = {
    "deploy/gradio_space/app.py": "app.py",
    "deploy/gradio_space/SPACE_README.md": "README.md",               # the Space needs its own README header
    "deploy/gradio_space/requirements-space.txt": "requirements.txt",  # the Space installs requirements.txt
    "src/predict.py": "src/predict.py",
    "src/promptguard_model.py": "src/promptguard_model.py",
    "src/encoder_utils.py": "src/encoder_utils.py",
    "src/onnx_utils.py": "src/onnx_utils.py",                         # model version 2 (ONNX int8)
}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for source, name in FILES.items():
        target = OUT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_DIR / source, target)
    assert not any(p.name == ".env" for p in OUT.rglob("*")), ".env must never be uploaded"
    print(f"Space files in {OUT.relative_to(PROJECT_DIR).as_posix()}:")
    for path in sorted(p for p in OUT.rglob("*") if p.is_file()):
        print("  ", path.relative_to(OUT).as_posix())


if __name__ == "__main__":
    main()
