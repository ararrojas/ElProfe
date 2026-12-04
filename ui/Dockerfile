# Reflex UI: thin client of the FitCoach API, served in single-port mode on :3000.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 REFLEX_TELEMETRY_ENABLED=false
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Compile the frontend at build time (bun + node deps), so `docker compose up` starts fast.
RUN reflex export --frontend-only --no-zip --env prod

EXPOSE 3000
CMD ["reflex", "run", "--env", "prod", "--single-port", "--backend-host", "0.0.0.0"]
