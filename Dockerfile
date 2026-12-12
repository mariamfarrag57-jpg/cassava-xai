# Inference image: Gradio demo that returns the diagnosis and a Grad-CAM heatmap.
# Build:  docker build -t cassava-xai .
# Run:    docker run -p 7860:7860 -v $(pwd)/models:/app/models cassava-xai
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 \
    MODEL_PATH=/app/models/cassava_final.keras PYTHONPATH=/app/src

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY app/ app/
COPY configs/ configs/
COPY models/ models/

EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860')" || exit 1
CMD ["python", "app/app.py"]
