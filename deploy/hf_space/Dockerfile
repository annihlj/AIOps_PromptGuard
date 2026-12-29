# Hugging Face Space for PromptGuard: FastAPI (internal, port 8000) + chat demo (public, port 7860).
# Built from the folder that deploy/hf_space/build_space.py creates. See deploy/hf_space/HOSTING.md.
FROM python:3.14-slim

# Hugging Face runs the container as user 1000; caches must be writable for that user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PROMPTGUARD_API_URL=http://127.0.0.1:8000
WORKDIR /home/user/app

# Packages first (cached layer). CPU version of torch: much smaller than the default CUDA build.
COPY --chown=user requirements-inference.txt requirements-app.txt ./
RUN pip install --no-cache-dir --user --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-app.txt

COPY --chown=user . .
RUN chmod +x start.sh
EXPOSE 7860
CMD ["./start.sh"]
