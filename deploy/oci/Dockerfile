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
COPY scripts/collect_forward.py scripts/forward_probe.py scripts/forward_handoff.py scripts/forward_report.py scripts/
USER 10001:10001
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 CMD ["python","scripts/collect_forward.py","--health"]
CMD ["python","scripts/collect_forward.py","--watch"]
