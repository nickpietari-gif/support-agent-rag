FROM python:3.12.8-slim-bookworm

# HOME and the model cache must be writable by any user id (see docker-compose.yml).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    HOME=/app/.cache \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY prompts/ prompts/
RUN mkdir -p .cache logs && chmod 777 .cache logs

# The index is rebuilt on every start, so it always matches the mounted knowledge base.
CMD ["sh", "-c", "python -m support_agent.index build && python -m support_agent.chat"]
