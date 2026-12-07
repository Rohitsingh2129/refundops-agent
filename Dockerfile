FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    MODEL_CACHE=/opt/models

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY ui ui
COPY evals evals
COPY fixtures fixtures
COPY knowledge knowledge
COPY scripts scripts

# pull the embedding model at build time, so the first request isn't stuck downloading it
RUN python -c "from app.rag.retrieve import get_embedder; get_embedder()"

RUN useradd --create-home app && mkdir -p /data && chown -R app /data /opt/models
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "app.api:api", "--host", "0.0.0.0", "--port", "8000"]
