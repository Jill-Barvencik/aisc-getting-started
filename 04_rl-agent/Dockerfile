FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip
RUN pip install fastapi uvicorn pydantic httpx torch transformers accelerate trl datasets sentencepiece

COPY ./app.py /app/
COPY ./reward_model.py /app/
COPY ./feedback.json /app/


EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
