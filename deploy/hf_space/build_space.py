"""Collects everything the Hugging Face Space needs into build/hf_space/ (run from the project folder).

    python deploy/hf_space/build_space.py

Then upload the CONTENT of build/hf_space/ to the Space (see deploy/hf_space/HOSTING.md).
Only the files the running app needs are copied: no data, no notebooks, no models, no .env.
"""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = PROJECT_DIR / "build" / "hf_space"

FILES = [
    "app/api.py", "app/chat_demo.py",
    "src/predict.py", "src/promptguard_model.py", "src/encoder_utils.py", "src/request_log.py",
    ".streamlit/config.toml",
    "requirements-inference.txt", "requirements-app.txt",
]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for name in FILES:
        target = OUT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_DIR / name, target)
    shutil.copy2(HERE / "Dockerfile", OUT / "Dockerfile")
    shutil.copy2(HERE / "start.sh", OUT / "start.sh")
    shutil.copy2(HERE / "SPACE_README.md", OUT / "README.md")       # the Space needs its own README header
    assert not (OUT / ".env").exists()
    print(f"Space files in {OUT.relative_to(PROJECT_DIR)}:")
    for path in sorted(p for p in OUT.rglob("*") if p.is_file()):
        print("  ", path.relative_to(OUT).as_posix())


if __name__ == "__main__":
    main()
