"""Standardized Open-Source TTS Docker Microservice Worker Template.

Each open-source TTS model (CosyVoice, Fish Speech, F5-TTS, Kokoro, Piper, etc.)
runs inside its own isolated container to prevent PyTorch/CUDA/Transformers conflicts,
exposing the unified internal contract:
  - GET  /health
  - POST /synthesize/stream
  - POST /synthesize/batch
"""

from __future__ import annotations

import json
import math
import os
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def synthesize_audio_demo(text: str, sample_rate: int = 24000) -> bytes:
    """Replace this stub with the actual model inference call inside each container."""
    num_samples = max(480, min(sample_rate * 2, len(text) * 240))
    buf = bytearray()
    for i in range(num_samples):
        val = int(10000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        buf.extend(struct.pack("<h", val))
    return bytes(buf)


class OSSWorkerHandler(BaseHTTPRequestHandler):
    model_name = os.environ.get("TTS_MODEL_NAME", "oss-demo-worker")

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            body = json.dumps({"status": "ok", "model": self.model_name}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        text = req.get("text", "")
        pcm = synthesize_audio_demo(text)

        if self.path in ("/synthesize/stream", "/synthesize/batch"):
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.send_header("X-OSS-Model", self.model_name)
            self.end_headers()
            # Stream in 1024-byte chunks for /synthesize/stream
            if self.path == "/synthesize/stream":
                for i in range(0, len(pcm), 1024):
                    self.wfile.write(pcm[i : i + 1024])
                    self.wfile.flush()
            else:
                self.wfile.write(pcm)
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), OSSWorkerHandler)
    print(f"OSS TTS Worker ({OSSWorkerHandler.model_name}) listening on :{port}")
    server.serve_forever()
