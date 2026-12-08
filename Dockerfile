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
COPY skills skills
COPY mcp_server mcp_server

# pull the embedding model at build time, so the first request isn't stuck downloading it
RUN python -c "from app.rag.retrieve import get_embedder; get_embedder()"

RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown -R app /data /opt/models
USER app

# default is the whole app on one port, for single port hosts. compose runs api and ui separately
EXPOSE 7860
CMD ["sh", "scripts/start.sh"]
