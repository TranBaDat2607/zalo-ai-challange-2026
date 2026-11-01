# Final LifeMate solution. Runs fully offline: every model is baked into the image.
#
# Build, with the exported models in ./models (see src/lifemate/export_models.py):
#   docker build -f docker/Dockerfile -t lifemate:final .
# Run the way the organisers do, with the test split mounted at /data:
#   docker run --rm --gpus all --network none -v /path/to/private_test:/data -v "$PWD/result:/app/result" lifemate:final
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY docker/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src/lifemate /app/lifemate
COPY models /app/models

ENV PYTHONPATH=/app HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=2026
ENTRYPOINT ["python", "-m", "lifemate.solve", "--data", "/data", "--out", "/app/result", "--llm", "/app/models/llm", "--asr", "/app/models/asr"]
