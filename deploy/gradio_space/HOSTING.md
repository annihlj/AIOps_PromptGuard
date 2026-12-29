# Hosting the chat demo on Hugging Face (free Gradio Space)

The chat demo runs online as a Gradio Space on the free hardware "CPU Basic" (2 vCPU, 16 GB RAM).
`app.py` is the Gradio version of `app/chat_demo.py`: same model, same decision rule, same texts.
On the Space it loads the model directly (no separate API process). The FastAPI service (`app/api.py`)
stays the way to run PromptGuard locally.

## 1. Build the upload folder

From the project folder:

    python deploy/gradio_space/build_space.py

This creates `build/gradio_space/` (ignored by git) with app.py, README.md, requirements.txt
and the three model files in src/. It never contains `.env`.

## 2. Create the Space

On huggingface.co: New Space
- Space name: `promptguard`
- License: MIT
- SDK: Gradio, template Blank
- Hardware: CPU Basic (free). If only ZeroGPU can be chosen, that works too: the app runs on its CPU.
  ZeroGPU needs Python 3.12 and torch <= 2.13.0, which is why requirements-space.txt pins torch 2.13.0.
- Visibility: Public (so the demo link works without a Hugging Face account)

## 3. Add the secrets (Settings > Variables and secrets > New secret)

| Name | Value |
|---|---|
| MLFLOW_TRACKING_URI | same value as in the local `.env` |
| MLFLOW_TRACKING_USERNAME | same value as in the local `.env` |
| MLFLOW_TRACKING_PASSWORD | DagsHub token, same value as in the local `.env` |

Secrets are hidden and are not part of the Space files. Never upload `.env`.

## 4. Upload the files

Files tab > Add file > Upload files: drag the CONTENT of `build/gradio_space/` (including the
`src` folder) into the upload field, then "Commit changes to main".

The first build installs the packages and downloads the base model (about 1 GB). This takes
several minutes. When the status says "Running", the demo is online.

## Notes

- A free Space goes to sleep after 48 hours without visitors. Opening the link wakes it up
  (about 1 to 2 minutes). Open it a few minutes before a presentation.
- Latency on the shared CPU is higher than on a laptop. The latency target is measured locally.
- Prompts are not stored or logged on the Space. Only enter fictional data.
