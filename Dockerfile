FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
ENV STEMSEARCH_DATA=/data
VOLUME /data
EXPOSE 8000
# 0.0.0.0 is only inside the container: publish it with -p 127.0.0.1:8000:8000 (see README).
CMD ["uvicorn", "stemsearch.api:app", "--host", "0.0.0.0", "--port", "8000"]
