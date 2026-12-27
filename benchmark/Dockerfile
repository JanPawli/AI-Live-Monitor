# Reproducible Offline WAV-Replay Benchmark Container
# Build from repository root:
#   docker build -f benchmark/Dockerfile -t ai-live-monitor-benchmark .
# Run offline benchmark (mounting results out):
#   docker run --rm -v "$(pwd)/benchmark/results:/app/benchmark/results" ai-live-monitor-benchmark

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY benchmark/requirements-benchmark.txt /app/benchmark/requirements-benchmark.txt
RUN pip install --no-cache-dir -r /app/benchmark/requirements-benchmark.txt

# Copy frozen application intent/STT modules (read-only benchmark target)
COPY src/__init__.py /app/src/__init__.py
COPY src/models.py /app/src/models.py
COPY src/intent_analyzer.py /app/src/intent_analyzer.py
COPY src/multichannel_stt.py /app/src/multichannel_stt.py

# Copy isolated benchmark scripts and corpus
COPY benchmark/ /app/benchmark/

CMD ["python", "benchmark/evaluate.py"]
