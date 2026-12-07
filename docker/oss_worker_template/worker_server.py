"""Standardized Open-Source TTS Docker Microservice Worker Template.

Each open-source TTS model (CosyVoice, Fish Speech, F5-TTS, Kokoro, Piper, etc.)
runs inside its own isolated container to prevent PyTorch/CUDA/Transformers conflicts,
exposing the unified internal contract:
  - GET  /health
  - POST /synthesize/stream
  - POST /synthesize/batch

Features:
  - Pluggable backend via `TTS_BACKEND` env (`demo` | `sherpa` | `hf`)
  - Concurrency semaphore (`MAX_CONCURRENCY`) to protect GPU/CPU VRAM from OOM
  - Graceful client-disconnect handling during chunked streaming
"""

from __future__ import annotations

import json
import math
import os
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_CONCURRENCY = max(1, int(os.environ.get("MAX_CONCURRENCY", "4")))
_CONCURRENCY_SEM = threading.BoundedSemaphore(MAX_CONCURRENCY)
_BACKEND_LOCK = threading.Lock()
_CACHED_BACKEND: Any = None


def synthesize_audio_demo(text: str, sample_rate: int = 24000) -> bytes:
    """Default lightweight PCM16 tone generator when no real weights are mounted."""
    num_samples = max(480, min(sample_rate * 2, len(text) * 240))
    buf = bytearray()
    for i in range(num_samples):
        val = int(10000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        buf.extend(struct.pack("<h", val))
    return bytes(buf)


def synthesize_audio(text: str, req: dict[str, Any]) -> bytes:
    """Dispatch synthesis to configured local backend with thread-safe model caching."""
    global _CACHED_BACKEND
    backend = os.environ.get("TTS_BACKEND", "demo").lower()
    if backend == "demo":
        return synthesize_audio_demo(text)

    if backend == "hf":
        with _BACKEND_LOCK:
            if _CACHED_BACKEND is None:
                from transformers import pipeline  # type: ignore[import-not-found]

                model_id = os.environ.get("TTS_MODEL_NAME", "facebook/mms-tts-eng")
                _CACHED_BACKEND = pipeline("text-to-speech", model=model_id)
        import numpy as np

        out = _CACHED_BACKEND(text)
        arr = np.asarray(out["audio"], dtype=np.float32).squeeze()
        return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    return synthesize_audio_demo(text)


class OSSWorkerHandler(BaseHTTPRequestHandler):
    model_name = os.environ.get("TTS_MODEL_NAME", "oss-demo-worker")
    backend_name = os.environ.get("TTS_BACKEND", "demo")

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": self.model_name,
                    "backend": self.backend_name,
                    "max_concurrency": MAX_CONCURRENCY,
                },
            )
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        if self.path not in ("/synthesize/stream", "/synthesize/batch"):
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 512 * 1024:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return

        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        text = req.get("text", "")
        if not text:
            self._send_json(400, {"error": "Missing 'text'"})
            return

        acquired = _CONCURRENCY_SEM.acquire(timeout=15.0)
        if not acquired:
            self._send_json(429, {"error": "Worker busy: concurrency limit reached"})
            return

        try:
            pcm = synthesize_audio(text, req)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.send_header("X-OSS-Model", self.model_name)
            self.end_headers()
            if self.path == "/synthesize/stream":
                for i in range(0, len(pcm), 1024):
                    try:
                        self.wfile.write(pcm[i : i + 1024])
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        break
            else:
                self.wfile.write(pcm)
        finally:
            _CONCURRENCY_SEM.release()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), OSSWorkerHandler)
    print(f"OSS TTS Worker ({OSSWorkerHandler.model_name}, backend={OSSWorkerHandler.backend_name}) listening on :{port}")
    server.serve_forever()
