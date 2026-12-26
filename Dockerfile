FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libexpat1 curl && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch to keep image compact on Hugging Face Spaces / free VMs
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy==2.1.3 scipy==1.16.0 scikit-learn==1.7.0 \
    matplotlib==3.10.3 tqdm==4.67.1 rasterio requests pillow python-pptx

COPY ai ./ai
COPY docs ./docs

# Hugging Face Spaces runs containers as non-root UID 1000
RUN mkdir -p /app/ai/base/results/threat_archives && \
    chmod -R 777 /app/ai/base/results

ENV PYTHONPATH=/app \
    SF_HOST=0.0.0.0 \
    SF_PORT=7860 \
    SF_BACKGROUND_SCAN=1 \
    SF_RETENTION_DAYS=95 \
    SF_ARCHIVE_DIR=/app/ai/base/results/threat_archives

VOLUME ["/app/ai/base/results"]
EXPOSE 7860

HEALTHCHECK --interval=60s --timeout=5s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${SF_PORT}/api/health || exit 1

CMD ["python", "ai/base/api/server.py"]
