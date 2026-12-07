"""OpenAI `/v1/audio/speech`-compatible Unified HTTP Gateway Server.

Features:
  - POST /v1/audio/speech: OpenAI-compatible protocol (`model`, `input`, `voice`,
    `response_format`, `speed`) + `extra_body` passthrough (`reference_audio`,
    `emotion`, `ssml`, `provider`, `fallbacks`, `enable_word_timestamps`).
  - Automatic FFmpeg transcoding when the client requests an audio format not
    natively supported by the chosen provider.
  - GET /v1/tts/capabilities: Live registered provider capability matrix.
  - GET /v1/tts/catalog: Full 38-entry commercial + open-source catalog metadata.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .catalog import ProviderCatalog
from .gateway import UnifiedTTSGateway
from .transcoder import AudioTranscoder
from .types import AudioFormat, TTSRequestConfig

OPENAI_FORMAT_MAP: dict[str, tuple[AudioFormat, str]] = {
    "pcm": (AudioFormat.PCM_24KHZ_16BIT, "audio/pcm"),
    "mp3": (AudioFormat.MP3_128KBPS, "audio/mpeg"),
    "opus": (AudioFormat.OPUS_24KHZ, "audio/opus"),
    "wav": (AudioFormat.WAV_24KHZ, "audio/wav"),
    "ogg_opus": (AudioFormat.OGG_OPUS, "audio/ogg"),
}


class OpenAICompatibleTTSServer:
    """Zero-extra-dependency threaded HTTP server wrapping UnifiedTTSGateway."""

    def __init__(
        self,
        gateway: UnifiedTTSGateway,
        default_provider: str,
        catalog: ProviderCatalog | None = None,
        transcoder: AudioTranscoder | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.gateway = gateway
        self.default_provider = default_provider
        self.catalog = catalog or ProviderCatalog.load()
        self.transcoder = transcoder or AudioTranscoder()
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self.host, self.port = self._server.server_address
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/tts/capabilities":
                    self._send_json(200, {"providers": parent.gateway.list_capabilities()})
                elif self.path == "/v1/tts/catalog":
                    self._send_json(
                        200,
                        {
                            "version": parent.catalog.version,
                            "count": len(parent.catalog.all()),
                            "providers": [
                                {
                                    "id": e.id,
                                    "display_name": e.display_name,
                                    "category": e.category,
                                    "mode": e.mode.value,
                                    "deployment": e.deployment,
                                    "voice_cloning": e.voice_cloning,
                                    "emotion_control": e.emotion_control,
                                    "ssml": e.ssml,
                                }
                                for e in parent.catalog.all()
                            ],
                        },
                    )
                else:
                    self._send_json(404, {"error": "Not found"})

            def do_POST(self) -> None:
                if self.path != "/v1/audio/speech":
                    self._send_json(404, {"error": "Not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return

                text = req.get("input", "")
                if not text:
                    self._send_json(400, {"error": "Missing required field 'input'"})
                    return

                fmt_key = req.get("response_format", "pcm").lower()
                if fmt_key not in OPENAI_FORMAT_MAP:
                    self._send_json(400, {"error": f"Unsupported response_format: {fmt_key}"})
                    return
                target_fmt, content_type = OPENAI_FORMAT_MAP[fmt_key]

                extra_body = dict(req.get("extra_body") or {})
                provider_name = extra_body.pop("provider", None) or parent.default_provider
                fallbacks = extra_body.pop("fallbacks", None)
                enable_ts = bool(extra_body.pop("enable_word_timestamps", False))

                # Auto-bridge audio format via FFmpeg if provider doesn't natively support target_fmt
                provider_obj = parent.gateway.get_provider(provider_name)
                native_fmt = target_fmt
                needs_transcode = False
                if target_fmt not in provider_obj.capabilities.supported_audio_formats:
                    native_fmt = provider_obj.capabilities.supported_audio_formats[0]
                    needs_transcode = True

                tts_cfg = TTSRequestConfig(
                    voice=req.get("voice", "alloy"),
                    model=req.get("model"),
                    audio_format=native_fmt,
                    speed=float(req.get("speed", 1.0)),
                    enable_word_timestamps=enable_ts,
                    extra_params=extra_body,
                )

                async def run_synthesis() -> tuple[bytes, dict[str, Any]]:
                    async with parent.gateway.create_session(
                        tts_cfg, provider=provider_name, fallbacks=fallbacks
                    ) as session:
                        await session.push_text(text)
                        await session.end_input()
                        chunks = [frame.data async for frame in session]
                        raw_audio = b"".join(chunks)
                        if needs_transcode:
                            raw_audio = await parent.transcoder.transcode(
                                raw_audio, native_fmt, target_fmt
                            )
                        meta = {
                            "provider_used": session.metrics.provider_used,
                            "mode_used": session.metrics.mode_used.value if session.metrics.mode_used else "",
                            "transcoded": str(needs_transcode).lower(),
                            "source_format": native_fmt.value,
                            "target_format": target_fmt.value,
                        }
                        return raw_audio, meta

                try:
                    audio_bytes, meta = asyncio.run(run_synthesis())
                except Exception as exc:
                    self._send_json(502, {"error": str(exc)})
                    return

                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(audio_bytes)))
                self.send_header("X-TTS-Provider", meta["provider_used"])
                self.send_header("X-TTS-Mode", meta["mode_used"])
                self.send_header("X-TTS-Transcoded", meta["transcoded"])
                self.end_headers()
                self.wfile.write(audio_bytes)

        return Handler
