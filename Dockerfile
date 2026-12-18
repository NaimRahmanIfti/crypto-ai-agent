FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 QUANT_CONTAINER=1 QUANT_PAPER_AUTOSTART=0 \
    QUANT_STATE_DIR=/data QUANT_CACHE_DIR=/cache QUANT_FORWARD_DIR=/forward
WORKDIR /app
COPY requirements*.txt ./
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --only-binary=:all: -r requirements.txt -r requirements-postgres.txt \
    && useradd --uid 10001 --no-create-home quant \
    && install -d -o quant -g quant -m 0700 /data /cache /forward /vault \
    && mkdir -p config && echo '{}' > config/risk.json
COPY engine/ engine/
COPY scripts/ scripts/
COPY web/ web/
COPY reports/evaluation.json reports/
COPY server.py .
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz',timeout=3)"]
CMD ["python","server.py"]
