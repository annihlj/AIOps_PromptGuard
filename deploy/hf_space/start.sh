#!/bin/sh
# Starts the API in the background, waits until it is up, then starts the chat demo on the public port.
# The model credentials come from the Space secrets (MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME,
# MLFLOW_TRACKING_PASSWORD), which Hugging Face passes in as environment variables.
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 &

python - <<'PY'
import json, time, urllib.request
for _ in range(120):                       # up to 10 minutes: the first start downloads the base model
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
            print("API:", json.loads(r.read()))
            break
    except Exception:
        time.sleep(5)
else:
    print("API did not answer, the chat demo will show an error")
PY

exec python -m streamlit run app/chat_demo.py --server.port 7860 --server.address 0.0.0.0 \
    --server.headless true --server.enableCORS false --server.enableXsrfProtection false
