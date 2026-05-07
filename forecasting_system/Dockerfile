FROM python:3.11-slim

WORKDIR /app

# System deps for Prophet / statsmodels
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ python3-dev libpq-dev && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-run training so models exist at container start
RUN python train.py || echo "Training deferred to runtime"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
