FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY docs ./docs

# Models download on first request and the index lives in /app/data;
# mount a volume there to keep both between restarts.
ENV FASTEMBED_CACHE_PATH=/app/data/models
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
