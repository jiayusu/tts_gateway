"""Production ASGI Unified Streaming TTS Gateway Server (FastAPI + Uvicorn).

Endpoints:
  - POST /v1/audio/speech        : OpenAI-compatible HTTP chunked streaming TTS + extra_body + live FFmpeg transcoding
  - WS   /v1/audio/speech/ws     : Full-duplex WebSocket TTS (incremental text deltas in, audio frames out, instant cancel)
  - GET  /v1/tts/capabilities    : Live registered provider capability matrix
  - GET  /v1/tts/catalog         : v2 38-entry catalog metadata (backward compatible)
  - GET  /v1/tts/registry        : v3 two-tier CatalogRegistry (70+ providers, 211+ models) with query filters
  - GET  /healthz / /readyz      : Liveness & readiness probes (including circuit breaker state)
  - GET  /metrics                : Prometheus metrics exposition
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from .catalog import CatalogRegistry, ProviderCatalog
from .gateway import UnifiedTTSGateway
from .transcoder import AudioTranscoder
from .types import AudioFormat, ProviderMode, TTSRequestConfig

logger = logging.getLogger(__name__)

OPENAI_FORMAT_MAP: dict[str, tuple[AudioFormat, str]] = {
    "pcm": (AudioFormat.PCM_24KHZ_16BIT, "audio/pcm"),
    "mp3": (AudioFormat.MP3_128KBPS, "audio/mpeg"),
    "opus": (AudioFormat.OPUS_24KHZ, "audio/opus"),
    "wav": (AudioFormat.WAV_24KHZ, "audio/wav"),
    "ogg_opus": (AudioFormat.OGG_OPUS, "audio/ogg"),
}


class _TokenBucketLimiter:
    """Lightweight in-memory per-client token bucket rate limiter."""

    def __init__(self, rps: float, burst: int | None = None) -> None:
        self._rps = max(0.1, rps)
        self._burst = float(burst if burst is not None else max(1, int(rps * 2)))
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        tokens, last = self._buckets.get(key, (self._burst, now))
        tokens = min(self._burst, tokens + (now - last) * self._rps)
        if tokens < 1.0:
            self._buckets[key] = (tokens, now)
            return False
        self._buckets[key] = (tokens - 1.0, now)
        return True


def create_tts_app(
    gateway: UnifiedTTSGateway,
    default_provider: str,
    *,
    catalog: ProviderCatalog | None = None,
    registry: CatalogRegistry | None = None,
    transcoder: AudioTranscoder | None = None,
    api_keys: set[str] | None = None,
    max_body_bytes: int = 1024 * 1024,  # 1 MiB DoS guard
    rate_limit_rps: float | None = None,
) -> FastAPI:
    """Build the production FastAPI ASGI application wrapping UnifiedTTSGateway."""
    v2_catalog = catalog or ProviderCatalog.load()
    v3_registry = registry or CatalogRegistry.load()
    audio_transcoder = transcoder or AudioTranscoder()
    limiter = _TokenBucketLimiter(rate_limit_rps) if rate_limit_rps else None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await gateway.aclose()

    app = FastAPI(title="Unified Duplex Streaming TTS Gateway", version="3.1.0", lifespan=lifespan)

    def _check_auth(auth_header: str | None) -> bool:
        if not api_keys:
            return True
        if not auth_header:
            return False
        token = auth_header.removeprefix("Bearer ").removeprefix("bearer ").strip()
        return token in api_keys

    def _resolve_provider_and_format(
        provider_name: str, fmt_key: str
    ) -> tuple[Any, AudioFormat, AudioFormat, str, bool]:
        if fmt_key not in OPENAI_FORMAT_MAP:
            raise ValueError(f"Unsupported response_format: {fmt_key}")
        target_fmt, content_type = OPENAI_FORMAT_MAP[fmt_key]
        provider_obj = gateway.get_provider(provider_name)  # may raise KeyError
        native_fmt = target_fmt
        needs_transcode = False
        if target_fmt not in provider_obj.capabilities.supported_audio_formats:
            native_fmt = provider_obj.capabilities.supported_audio_formats[0]
            needs_transcode = True
        return provider_obj, native_fmt, target_fmt, content_type, needs_transcode

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        breakers = gateway.resilience.snapshot() if gateway.resilience is not None else {}
        return {
            "status": "ready",
            "registered_providers": list(gateway.list_capabilities().keys()),
            "ffmpeg_available": audio_transcoder.available,
            "circuit_breakers": breakers,
        }

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        if gateway.metrics_observer is not None and hasattr(gateway.metrics_observer, "render_prometheus"):
            body, content_type = gateway.metrics_observer.render_prometheus()
            return PlainTextResponse(body, media_type=content_type)
        return PlainTextResponse("# No metrics observer configured\n", media_type="text/plain; version=0.0.4")

    @app.get("/v1/tts/capabilities")
    async def list_capabilities() -> dict[str, Any]:
        return {"providers": gateway.list_capabilities()}

    @app.get("/v1/tts/catalog")
    async def list_catalog() -> dict[str, Any]:
        return {
            "version": v2_catalog.version,
            "count": len(v2_catalog.all()),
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
                for e in v2_catalog.all()
            ],
        }

    @app.get("/v1/tts/registry")
    async def list_registry(
        provider_id: str | None = None,
        category: str | None = None,
        adapter_family: str | None = None,
        integration_status: str | None = None,
        mode: str | None = None,
        language: str | None = None,
        require_voice_cloning: bool = False,
        require_emotion_control: bool = False,
    ) -> dict[str, Any]:
        mode_enum = ProviderMode(mode) if mode else None
        models = v3_registry.query_models(
            provider_id=provider_id,
            category=category,
            adapter_family=adapter_family,
            integration_status=integration_status,
            mode=mode_enum,
            language=language,
            require_voice_cloning=require_voice_cloning,
            require_emotion_control=require_emotion_control,
        )
        return {
            "version": v3_registry.version,
            "stats": v3_registry.stats(),
            "matched_count": len(models),
            "models": [
                {
                    "model_id": m.model_id,
                    "provider_id": m.provider_id,
                    "display_name": m.display_name,
                    "adapter_family": m.adapter_family,
                    "integration_status": m.integration_status,
                    "mode": m.mode.value,
                    "voice_cloning": m.voice_cloning,
                    "emotion_control": m.emotion_control,
                    "ssml": m.ssml,
                    "languages": list(m.languages),
                }
                for m in models
            ],
        }

    @app.post("/v1/audio/speech")
    async def audio_speech(request: Request):
        request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:12]

        if not _check_auth(request.headers.get("Authorization")):
            return JSONResponse(status_code=401, content={"error": "Unauthorized"})

        client_key = request.headers.get("Authorization") or (request.client.host if request.client else "anon")
        if limiter is not None and not limiter.allow(client_key):
            return JSONResponse(status_code=429, content={"error": "Rate limit exceeded"})

        content_length = request.headers.get("Content-Length")
        if content_length is not None:
            try:
                if int(content_length) > max_body_bytes:
                    return JSONResponse(status_code=413, content={"error": "Request body too large"})
            except ValueError:
                return JSONResponse(status_code=400, content={"error": "Invalid Content-Length header"})

        raw_body = await request.body()
        if len(raw_body) > max_body_bytes:
            return JSONResponse(status_code=413, content={"error": "Request body too large"})

        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return JSONResponse(status_code=400, content={"error": f"Invalid JSON: {exc}"})

        if not isinstance(req, dict):
            return JSONResponse(status_code=400, content={"error": "JSON body must be an object"})

        text = req.get("input", "")
        if not isinstance(text, str) or not text:
            return JSONResponse(status_code=400, content={"error": "Missing required field 'input'"})

        fmt_key = str(req.get("response_format", "pcm")).lower()
        extra_body = dict(req.get("extra_body") or {})
        provider_name = extra_body.pop("provider", None) or default_provider
        fallbacks = extra_body.pop("fallbacks", None)
        enable_ts = bool(extra_body.pop("enable_word_timestamps", False))
        enable_visemes = bool(extra_body.pop("enable_visemes", False))
        sanitize_text = bool(extra_body.pop("sanitize_text", False))
        pitch = float(extra_body.pop("pitch", 0.0))
        emotion = extra_body.pop("emotion", None)
        frame_duration_ms = extra_body.pop("frame_duration_ms", None)
        enable_pacing = bool(extra_body.pop("enable_pacing", False))

        try:
            provider_obj, native_fmt, target_fmt, content_type, needs_transcode = _resolve_provider_and_format(
                provider_name, fmt_key
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": str(exc)})

        try:
            speed = float(req.get("speed", 1.0))
        except (TypeError, ValueError):
            return JSONResponse(status_code=400, content={"error": "Invalid 'speed' value"})

        tts_cfg = TTSRequestConfig(
            voice=str(req.get("voice", "alloy")),
            model=req.get("model"),
            audio_format=native_fmt,
            speed=speed,
            pitch=pitch,
            emotion=str(emotion) if emotion is not None else None,
            enable_word_timestamps=enable_ts,
            enable_visemes=enable_visemes,
            sanitize_text=sanitize_text,
            frame_duration_ms=int(frame_duration_ms) if frame_duration_ms is not None else None,
            enable_pacing=enable_pacing,
            extra_params=extra_body,
        )

        # Open session and stream frames live without buffering the full response
        session = gateway.create_session(tts_cfg, provider=provider_name, fallbacks=fallbacks)
        session.start()
        await session.push_text(text)
        await session.end_input()

        async def _raw_frame_bytes() -> AsyncIterator[bytes]:
            try:
                async for frame in session:
                    if await request.is_disconnected():
                        await session.cancel()
                        break
                    if frame.data:
                        yield frame.data
            finally:
                await session.close()

        # Pull the first chunk eagerly so upfront provider errors return proper 502 JSON
        # instead of failing after HTTP 200 headers are already sent.
        stream_iter = audio_transcoder.transcode_stream(
            _raw_frame_bytes(), native_fmt, target_fmt, chunk_size=tts_cfg.chunk_size_bytes
        )
        try:
            first_chunk = await anext(stream_iter, b"")
        except Exception as exc:
            await session.cancel()
            await session.close()
            logger.warning("TTS synthesis failed [req=%s provider=%s]: %s", request_id, provider_name, exc)
            return JSONResponse(status_code=502, content={"error": str(exc)})

        async def _body_generator() -> AsyncIterator[bytes]:
            try:
                if first_chunk:
                    yield first_chunk
                async for chunk in stream_iter:
                    if await request.is_disconnected():
                        await session.cancel()
                        break
                    yield chunk
            finally:
                await stream_iter.aclose()
                await session.close()

        headers = {
            "X-Request-Id": request_id,
            "X-TTS-Provider": session.metrics.provider_used or provider_obj.name,
            "X-TTS-Mode": session.metrics.mode_used.value if session.metrics.mode_used else provider_obj.mode.value,
            "X-TTS-Transcoded": str(needs_transcode).lower(),
            "X-TTS-Streaming": "true",
        }
        return StreamingResponse(_body_generator(), media_type=content_type, headers=headers)

    @app.websocket("/v1/audio/speech/ws")
    async def audio_speech_ws(websocket: WebSocket) -> None:
        """Persistent multi-turn full-duplex WebSocket endpoint with instant barge-in.

        One WebSocket connection supports unlimited sequential turns:
          - `start`  : begins a new synthesis turn (auto-cancels any previous active turn)
          - `text`   : pushes an incremental text delta to the active turn
          - `end`    : finishes text input for the active turn; emits `done` and stays connected
          - `cancel` : immediately barges in / cancels active turn; emits `cancelled` and stays connected
          - `close`  : cleanly closes the WebSocket connection
        """
        if not _check_auth(websocket.headers.get("Authorization")):
            await websocket.close(code=4401, reason="Unauthorized")
            return
        await websocket.accept()

        send_lock = asyncio.Lock()
        active_session = None
        active_turn_id: str | None = None
        sender_task: asyncio.Task[None] | None = None

        async def _ws_send_json(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        async def _ws_send_bytes(data: bytes) -> None:
            async with send_lock:
                await websocket.send_bytes(data)

        async def _stop_active_turn(*, cancel: bool) -> str | None:
            nonlocal active_session, active_turn_id, sender_task
            stopped_id = active_turn_id
            if active_session is not None:
                if cancel:
                    await active_session.cancel()
                else:
                    await active_session.end_input()
            if sender_task is not None:
                if cancel and not sender_task.done():
                    sender_task.cancel()
                await asyncio.gather(sender_task, return_exceptions=True)
                sender_task = None
            if active_session is not None:
                await active_session.close()
                active_session = None
            active_turn_id = None
            return stopped_id

        try:
            while True:
                raw_msg = await websocket.receive_text()
                try:
                    msg = json.loads(raw_msg)
                except Exception as exc:
                    await _ws_send_json({"type": "error", "error": f"Invalid JSON: {exc}"})
                    continue

                mtype = msg.get("type")

                if mtype == "close":
                    await _stop_active_turn(cancel=True)
                    await websocket.close(code=1000)
                    break

                if mtype == "start":
                    # Auto-barge-in if a previous turn is still active on this persistent WS
                    if active_session is not None:
                        prev_id = await _stop_active_turn(cancel=True)
                        await _ws_send_json({"type": "cancelled", "turn_id": prev_id})

                    turn_id = str(msg.get("turn_id") or uuid.uuid4().hex[:10])
                    fmt_key = str(msg.get("response_format", "pcm")).lower()
                    provider_name = msg.get("provider") or default_provider
                    fallbacks = msg.get("fallbacks")
                    extra_body = dict(msg.get("extra_body") or {})
                    emotion = msg.get("emotion", extra_body.pop("emotion", None))
                    pitch = float(msg.get("pitch", extra_body.pop("pitch", 0.0)))
                    frame_dur = msg.get("frame_duration_ms", extra_body.pop("frame_duration_ms", None))

                    try:
                        provider_obj, native_fmt, target_fmt, _, needs_transcode = (
                            _resolve_provider_and_format(provider_name, fmt_key)
                        )
                    except (ValueError, KeyError) as exc:
                        await _ws_send_json({"type": "error", "turn_id": turn_id, "error": str(exc)})
                        continue

                    tts_cfg = TTSRequestConfig(
                        voice=str(msg.get("voice", "alloy")),
                        model=msg.get("model"),
                        audio_format=native_fmt,
                        speed=float(msg.get("speed", 1.0)),
                        pitch=pitch,
                        emotion=str(emotion) if emotion is not None else None,
                        enable_word_timestamps=bool(msg.get("enable_word_timestamps", False)),
                        enable_visemes=bool(msg.get("enable_visemes", False)),
                        sanitize_text=bool(msg.get("sanitize_text", False)),
                        frame_duration_ms=int(frame_dur) if frame_dur is not None else None,
                        enable_pacing=bool(msg.get("enable_pacing", False)),
                        extra_params=extra_body,
                    )

                    turn_session = gateway.create_session(tts_cfg, provider=provider_name, fallbacks=fallbacks)
                    turn_session.start()
                    active_session = turn_session
                    active_turn_id = turn_id

                    await _ws_send_json(
                        {
                            "type": "started",
                            "turn_id": turn_id,
                            "provider": provider_obj.name,
                            "mode": provider_obj.mode.value,
                            "transcoded": needs_transcode,
                            "format": target_fmt.value,
                        }
                    )

                    pending_events: list[dict[str, Any]] = []

                    async def _flush_pending_events() -> None:
                        while pending_events:
                            ev = pending_events.pop(0)
                            await _ws_send_json(ev)

                    async def _raw_ws_bytes(sess=turn_session, tid=turn_id) -> AsyncIterator[bytes]:
                        async for frame in sess:
                            actions = frame.metadata.get("actions")
                            if actions:
                                pending_events.append(
                                    {
                                        "type": "action",
                                        "turn_id": tid,
                                        "segment_index": frame.segment_index,
                                        "actions": list(actions),
                                    }
                                )
                            if frame.timestamps:
                                pending_events.append(
                                    {
                                        "type": "timestamps",
                                        "turn_id": tid,
                                        "segment_index": frame.segment_index,
                                        "timestamps": [
                                            {
                                                "word": t.word,
                                                "start_ms": t.start_ms,
                                                "end_ms": t.end_ms,
                                            }
                                            for t in frame.timestamps
                                        ],
                                    }
                                )
                            if frame.visemes:
                                pending_events.append(
                                    {
                                        "type": "visemes",
                                        "turn_id": tid,
                                        "segment_index": frame.segment_index,
                                        "audio_offset_ms": frame.audio_offset_ms,
                                        "visemes": [
                                            {
                                                "viseme": v.viseme,
                                                "start_ms": v.start_ms,
                                                "end_ms": v.end_ms,
                                                "weight": v.weight,
                                            }
                                            for v in frame.visemes
                                        ],
                                    }
                                )
                            if frame.data:
                                yield frame.data

                    async def _send_audio(
                        sess=turn_session,
                        tid=turn_id,
                        nfmt=native_fmt,
                        tfmt=target_fmt,
                        csize=tts_cfg.chunk_size_bytes,
                    ) -> None:
                        nonlocal active_session, active_turn_id, sender_task
                        try:
                            async for chunk in audio_transcoder.transcode_stream(
                                _raw_ws_bytes(sess, tid), nfmt, tfmt, chunk_size=csize
                            ):
                                # Emit synced timestamps/visemes/actions right as transcoded audio leaves
                                await _flush_pending_events()
                                await _ws_send_bytes(chunk)
                            if not sess.metrics.cancelled:
                                await _flush_pending_events()
                                await _ws_send_json(
                                    {
                                        "type": "done",
                                        "turn_id": tid,
                                        "metrics": {
                                            "provider_used": sess.metrics.provider_used,
                                            "mode_used": sess.metrics.mode_used.value if sess.metrics.mode_used else "",
                                            "ttfa_ms": sess.metrics.ttfa_ms,
                                            "total_frames": sess.metrics.total_frames,
                                            "total_bytes": sess.metrics.total_bytes,
                                            "cancelled": sess.metrics.cancelled,
                                        },
                                    }
                                )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            try:
                                await _ws_send_json({"type": "error", "turn_id": tid, "error": str(exc)})
                            except Exception:
                                pass
                        finally:
                            await sess.close()
                            # Guard with turn_id so a finished turn never clobbers a newer turn
                            if active_turn_id == tid:
                                active_session = None
                                active_turn_id = None
                                sender_task = None

                    sender_task = asyncio.create_task(_send_audio())

                elif mtype == "text":
                    if active_session is None:
                        await _ws_send_json({"type": "error", "error": "No active turn; send type='start' first"})
                        continue
                    delta = msg.get("delta", "")
                    if delta:
                        await active_session.push_text(str(delta))

                elif mtype == "end":
                    # Non-blocking end_input: keep WS receive loop open for barge-in cancel/start during playback!
                    if active_session is not None:
                        await active_session.end_input()

                elif mtype == "cancel":
                    cancelled_id = await _stop_active_turn(cancel=True)
                    await _ws_send_json({"type": "cancelled", "turn_id": cancelled_id})

                else:
                    await _ws_send_json({"type": "error", "error": f"Unknown message type: {mtype}"})
        except WebSocketDisconnect:
            await _stop_active_turn(cancel=True)
        finally:
            await _stop_active_turn(cancel=True)

    return app


class OpenAICompatibleTTSServer:
    """Embeddable Uvicorn ASGI server wrapper around `create_tts_app` (backward compatible)."""

    def __init__(
        self,
        gateway: UnifiedTTSGateway,
        default_provider: str,
        catalog: ProviderCatalog | None = None,
        transcoder: AudioTranscoder | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        registry: CatalogRegistry | None = None,
        api_keys: set[str] | None = None,
        max_body_bytes: int = 1024 * 1024,
        rate_limit_rps: float | None = None,
    ) -> None:
        self.gateway = gateway
        self.default_provider = default_provider
        self.catalog = catalog or ProviderCatalog.load()
        self.registry = registry or CatalogRegistry.load()
        self.transcoder = transcoder or AudioTranscoder()
        self.app = create_tts_app(
            gateway,
            default_provider,
            catalog=self.catalog,
            registry=self.registry,
            transcoder=self.transcoder,
            api_keys=api_keys,
            max_body_bytes=max_body_bytes,
            rate_limit_rps=rate_limit_rps,
        )
        # Pre-bind socket so port=0 immediately resolves to an ephemeral OS port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(128)
        self.host, self.port = self._sock.getsockname()
        self._config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(self._config)
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/v1/audio/speech/ws"

    def start(self) -> None:
        def _run() -> None:
            asyncio.run(self._server.serve(sockets=[self._sock]))

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while not self._server.started and time.monotonic() < deadline:
            time.sleep(0.01)

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        try:
            self._sock.close()
        except OSError:
            pass
