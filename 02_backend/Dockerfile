FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel
RUN pip install fastapi uvicorn[standard] httpx transformers==4.43.3 trl==0.9.6

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

ENV HF_HOME=/root/.cache/huggingface
RUN mkdir -p /root/.cache/huggingface

WORKDIR /app
COPY main.py /app/main.py

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

