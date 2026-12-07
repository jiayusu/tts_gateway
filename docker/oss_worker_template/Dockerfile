FROM python:3.11-slim

WORKDIR /app
COPY worker_server.py /app/worker_server.py

# Install model-specific PyTorch/CUDA/ONNX dependencies here in isolation
# Example (Kokoro CPU): RUN pip install --no-cache-dir kokoro-onnx soundfile

ENV PORT=8080
ENV TTS_MODEL_NAME=oss-worker-template
EXPOSE 8080

CMD ["python3", "worker_server.py"]
