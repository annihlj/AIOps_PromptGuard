# Hosting the PromptGuard demo on Hugging Face Spaces

The Space runs **one Docker container** with two processes:

| Process | Port | Visible from outside |
|---|---|---|
| FastAPI (`app/api.py`), loads `models:/promptguard@champion` once | 8000 | no, only inside the container |
| Chat demo (`app/chat_demo.py`), calls the API via `PROMPTGUARD_API_URL` | 7860 | yes, this is the Space page |

So the public demo uses exactly the same API and registered model as everything else in the repo.

## 1. Build the Space folder

From the project folder:

```bash
python deploy/hf_space/build_space.py
```

This creates `build/hf_space/` with only the files the app needs (no data, notebooks, models or `.env`).
`build/` is in `.gitignore`.

## 2. Create the Space (once)

1. Log in at huggingface.co, then **New → Space**.
2. Name `promptguard`, SDK **Docker**, template **Blank**, hardware **CPU basic (free)**, visibility **Public**.
3. **Settings → Variables and secrets → New secret**, three times (same values as in your `.env`):
   - `MLFLOW_TRACKING_URI`
   - `MLFLOW_TRACKING_USERNAME`
   - `MLFLOW_TRACKING_PASSWORD` (the DagsHub token)

   Secrets are passed to the container as environment variables and are never shown on the Space page.

## 3. Upload

**Files → Add file → Upload files**, drag in the **content** of `build/hf_space/` (the folders `app`, `src`,
`.streamlit` and the files next to them), then **Commit**. Hugging Face builds the image automatically.

The first build takes about 10 to 15 minutes (torch). The first start also downloads the base model (about 1 GB),
so the page can show "PromptGuard-API ist nicht erreichbar" for a few minutes. Reload after that.

## 4. Update after a change

Run `build_space.py` again and upload the changed files. Moving the `champion` alias to a new model version
needs no new upload: restart the Space (**Settings → Restart**) and it loads the new champion.

## Notes

- **Latency:** the free CPU is slower than a laptop, so response times above 100 ms are expected on the Space.
  The 100 ms target is measured on the benchmark laptop (README).
- **Privacy:** the demo asks users to enter fictional data only. Prompt texts are not stored. The request log
  inside the container (`logs/requests.jsonl`) holds no prompt text and is lost when the Space restarts.
- **Sleep:** free Spaces go to sleep after a while without visitors. Open the page a few minutes before a presentation.
