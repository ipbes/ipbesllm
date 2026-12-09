# The chat API (src/api.py). Search is in Azure AI Search; settings and keys
# come from the environment, never from the image (see .dockerignore).
#
#     docker build -t ibok-chat .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    SEARCH_BACKEND=azure

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY . .
RUN useradd --system --no-create-home chat
USER chat

EXPOSE 8000
# One worker: the limits are kept in memory. No access log: it would record
# visitors' addresses.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--no-access-log", "--no-proxy-headers", "--timeout-graceful-shutdown", "20"]
