FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime dependencies cleanly and apply OS security patches
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip setuptools wheel && pip install -r requirements.txt

COPY pitchiq ./pitchiq
COPY docs ./docs
COPY reports ./reports
COPY scripts ./scripts
COPY tests ./tests
COPY start_pitchiq.py README.md LICENSE CHANGELOG.md CONTRIBUTING.md SECURITY.md CODE_OF_CONDUCT.md .env.example ./

RUN pip install --no-deps -e . && useradd --create-home pitchiq && chown -R pitchiq:pitchiq /app
USER pitchiq

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["sh", "-c", "exec uvicorn pitchiq.api.server:app --host 0.0.0.0 --port 8000 --workers 1 --proxy-headers --forwarded-allow-ips \"${PITCHIQ_TRUSTED_PROXIES:-127.0.0.1}\""]
