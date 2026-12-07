FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY tts_gateway ./tts_gateway

RUN pip install --no-cache-dir .

ENV HOST=0.0.0.0
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["python3", "-c", "import uvicorn; from tts_gateway import UnifiedTTSGateway, create_tts_app; from tts_gateway.testing import MockBidirectionalProvider; gw=UnifiedTTSGateway(); gw.register(MockBidirectionalProvider('demo')); uvicorn.run(create_tts_app(gw, default_provider='demo'), host='0.0.0.0', port=8000)"]
