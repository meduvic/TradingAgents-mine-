# TFlow — image with the bot + ccxt, no build tools needed
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=UTC

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 tflow

COPY pyproject.toml README.md ./
COPY tflow ./tflow
COPY config.example.yaml ./
RUN pip install --no-cache-dir -e '.[exchange]' && chown -R tflow:tflow /app

USER tflow
# state/logs/data/reports are mounted volumes so a container restart keeps the position
VOLUME ["/app/state", "/app/logs", "/app/data", "/app/reports"]

ENTRYPOINT ["python", "-m", "tflow"]
CMD ["status"]
