# 04_rl-agent/Dockerfile
FROM python:3.11-slim

# Schnelleres/saubereres Python in Containern
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# (Optional) System-Tools; hier minimal halten
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Abhängigkeiten installieren
# Torch CPU-Wheel direkt vom offiziellen Index
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir fastapi uvicorn httpx pydantic

# Projektdateien (app.py, train_rl.py, etc.) ins Image
COPY . /app

# Expose API-Port
EXPOSE 8001

# Standard-ENV kannst du besser in docker-compose setzen,
# aber hier sind sinnvolle Defaults (optional):
# ENV FEEDBACK_FILE=/app/feedback.json
# ENV POLICY_WEIGHTS=/app/policy_value.pt
# ENV TRAIN_THRESHOLD=10
# ENV MIN_TRAIN_INTERVAL_SEC=60

# Starte den FastAPI-Server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
