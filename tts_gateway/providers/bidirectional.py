"""Native Bidirectional Streaming TTS Providers (WebSocket full-duplex).

Supported mainstream vendors:
  - ElevenLabs (WebSocket stream-input API)
  - Cartesia Sonic (WebSocket continuation API)
  - Volcengine / Doubao Seed-TTS (火山引擎豆包双向流式 WebSocket v3 二进制帧协议)
  - Alibaba DashScope CosyVoice (阿里百炼 CosyVoice 双向流式 WebSocket，含 task-started 握手与词级时间戳)
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

from ..base import BaseTTSProvider, BidirectionalSession
from ..types import (
    AudioFormat,
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    TTSRequestConfig,
    WordTimestamp,
)


class WebSocketClient(Protocol):
    """Minimal pluggable WebSocket interface (compatible with `websockets`, `aiohttp`, or mocks)."""

    async def send(self, data: str | bytes) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> None: ...


WebSocketConnector = Callable[[str, dict[str, str]], Any]


async def _default_ws_connect(url: str, headers: dict[str, str]) -> WebSocketClient:
    try:
        import websockets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ProviderExecutionError(
            "The 'websockets' package is required for live WebSocket connections "
            "(pip install websockets), or inject a custom ws_connector."
        ) from exc
    return await websockets.connect(
        url,
        additional_headers=headers,
        ping_interval=20,
        ping_timeout=20,
        close_timeout=0.3,
    )


def _is_ws_closed_error(exc: BaseException) -> bool:
    """Detect normal WebSocket closure exceptions without hard-depending on websockets."""
    cls_name = type(exc).__name__
    return cls_name in ("ConnectionClosedOK", "ConnectionClosed", "WebSocketDisconnect")


# ---------------------------------------------------------------------------
# Volcengine v3 Binary Frame Codec (4-byte header + event + [session_id] + payload)
# ---------------------------------------------------------------------------
VOLC_EVENT_START_CONNECTION = 1
VOLC_EVENT_FINISH_CONNECTION = 2
VOLC_EVENT_CONNECTION_STARTED = 50
VOLC_EVENT_CONNECTION_FAILED = 51
VOLC_EVENT_START_SESSION = 100
VOLC_EVENT_FINISH_SESSION = 102
VOLC_EVENT_CANCEL_SESSION = 103
VOLC_EVENT_SESSION_STARTED = 150
VOLC_EVENT_SESSION_FINISHED = 152
VOLC_EVENT_SESSION_FAILED = 153
VOLC_EVENT_TASK_REQUEST = 200
VOLC_EVENT_TTS_SENTENCE_START = 350
VOLC_EVENT_TTS_SENTENCE_END = 351
VOLC_EVENT_TTS_RESPONSE = 352


def encode_volcengine_frame(
    event: int,
    payload: dict[str, Any],
    *,
    session_id: str | None = None,
) -> bytes:
    """Encode a Volcengine Seed-TTS v3 binary WebSocket client frame."""
    # Byte 0: protocol_version=1 (0x1), header_size=1*4 bytes (0x1) -> 0x11
    # Byte 1: msg_type=FULL_CLIENT_REQUEST (0x1), msg_flags=WITH_EVENT (0x4) -> 0x14
    # Byte 2: serialization=JSON (0x1), compression=NONE (0x0) -> 0x10
    # Byte 3: reserved -> 0x00
    header = bytes((0x11, 0x14, 0x10, 0x00))
    buf = bytearray(header)
    buf.extend(struct.pack(">I", event))
    if session_id is not None:
        sid_bytes = session_id.encode("utf-8")
        buf.extend(struct.pack(">I", len(sid_bytes)))
        buf.extend(sid_bytes)
    payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    buf.extend(struct.pack(">I", len(payload_bytes)))
    buf.extend(payload_bytes)
    return bytes(buf)


def decode_volcengine_frame(data: bytes) -> dict[str, Any]:
    """Decode a Volcengine Seed-TTS v3 binary WebSocket server frame."""
    if len(data) < 4:
        raise ProviderExecutionError("Volcengine binary frame too short")
    header_size = (data[0] & 0x0F) * 4
    msg_type = (data[1] >> 4) & 0x0F
    msg_flags = data[1] & 0x0F
    serialization = (data[2] >> 4) & 0x0F
    pos = header_size

    # Error frame (msg_type == 0xF)
    if msg_type == 0x0F:
        code = struct.unpack_from(">I", data, pos)[0] if pos + 4 <= len(data) else 0
        pos += 4
        msg_len = struct.unpack_from(">I", data, pos)[0] if pos + 4 <= len(data) else 0
        pos += 4
        err_msg = data[pos : pos + msg_len].decode("utf-8", "ignore")
        return {"msg_type": "error", "event": VOLC_EVENT_SESSION_FAILED, "code": code, "message": err_msg}

    event = 0
    if msg_flags & 0x04:
        event = struct.unpack_from(">I", data, pos)[0]
        pos += 4

    # Connection-level events (< 100) do not carry a session_id field
    session_id = ""
    if event >= 100 and pos + 4 <= len(data):
        sid_len = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        session_id = data[pos : pos + sid_len].decode("utf-8", "ignore")
        pos += sid_len

    payload_bytes = b""
    if pos + 4 <= len(data):
        payload_len = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        payload_bytes = data[pos : pos + payload_len]

    # Audio-only response (msg_type == 0xB)
    if msg_type == 0x0B:
        return {"msg_type": "audio", "event": event, "session_id": session_id, "audio": payload_bytes}

    # Full server JSON response (msg_type == 0x9)
    parsed: Any = {}
    if serialization == 0x01 and payload_bytes:
        parsed = json.loads(payload_bytes.decode("utf-8"))
    return {"msg_type": "json", "event": event, "session_id": session_id, "payload": parsed}


# ---------------------------------------------------------------------------
# 1. ElevenLabs Native Bidirectional Provider
# ---------------------------------------------------------------------------
class _ElevenLabsSession(BidirectionalSession):
    def __init__(self, ws: WebSocketClient, config: TTSRequestConfig) -> None:
        self._ws = ws
        self._config = config
        self._closed = False
        self._cancelled = False

    async def send_text(self, delta: str) -> None:
        if self._closed or self._cancelled:
            return
        await self._ws.send(json.dumps({"text": delta, "try_trigger_generation": True}))

    async def end_input(self) -> None:
        if self._closed or self._cancelled:
            return
        await self._ws.send(json.dumps({"text": ""}))

    async def receive_frames(self) -> AsyncIterator[AudioFrame]:
        seq = 0
        while not self._closed and not self._cancelled:
            try:
                raw = await self._ws.recv()
            except Exception as exc:
                if self._closed or self._cancelled or _is_ws_closed_error(exc):
                    break
                raise ProviderExecutionError(f"ElevenLabs WS recv error: {exc}") from exc
            if isinstance(raw, bytes):
                yield AudioFrame(
                    data=raw,
                    audio_format=self._config.audio_format,
                    sequence=seq,
                    provider="elevenlabs",
                    mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                )
                seq += 1
                continue
            payload = json.loads(raw)
            if payload.get("error"):
                raise ProviderExecutionError(f"ElevenLabs error: {payload.get('message') or payload.get('error')}")
            if payload.get("isFinal"):
                break
            audio_b64 = payload.get("audio")
            timestamps: list[WordTimestamp] = []
            alignment = payload.get("normalizedAlignment") or payload.get("alignment")
            if alignment and self._config.enable_word_timestamps:
                chars = alignment.get("chars", [])
                starts = alignment.get("charStartTimesMs", [])
                durs = alignment.get("charDurationsMs", [])
                for ch, st, dur in zip(chars, starts, durs):
                    timestamps.append(WordTimestamp(word=ch, start_ms=float(st), end_ms=float(st + dur)))
            if audio_b64:
                yield AudioFrame(
                    data=base64.b64decode(audio_b64),
                    audio_format=self._config.audio_format,
                    sequence=seq,
                    timestamps=timestamps,
                    provider="elevenlabs",
                    mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                )
                seq += 1

    async def cancel(self) -> None:
        self._cancelled = True
        await self.close()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._ws.close()


class ElevenLabsBidirectionalProvider(BaseTTSProvider):
    """ElevenLabs WebSocket stream-input adapter (eleven_flash_v2_5 / eleven_multilingual_v2)."""

    name = "elevenlabs"
    capabilities = ProviderCapabilities(
        streaming_text_input=True,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=True,
        supported_audio_formats=(
            AudioFormat.PCM_16KHZ_16BIT,
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.PCM_44KHZ_16BIT,
            AudioFormat.MP3_128KBPS,
            AudioFormat.MULAW_8KHZ,
        ),
        max_text_length=5000,
    )

    _FORMAT_MAP = {
        AudioFormat.PCM_16KHZ_16BIT: "pcm_16000",
        AudioFormat.PCM_24KHZ_16BIT: "pcm_24000",
        AudioFormat.PCM_44KHZ_16BIT: "pcm_44100",
        AudioFormat.MP3_128KBPS: "mp3_44100_128",
        AudioFormat.MULAW_8KHZ: "ulaw_8000",
    }

    def __init__(
        self,
        api_key: str,
        default_model: str = "eleven_flash_v2_5",
        base_url: str = "wss://api.elevenlabs.io/v1/text-to-speech",
        ws_connector: WebSocketConnector | None = None,
    ) -> None:
        self._api_key = api_key
        self._default_model = default_model
        self._base_url = base_url.rstrip("/")
        self._ws_connector = ws_connector or _default_ws_connect

    async def open_bidirectional_session(self, config: TTSRequestConfig) -> BidirectionalSession:
        self.validate_config(config)
        model_id = config.model or self._default_model
        output_fmt = self._FORMAT_MAP[config.audio_format]
        url = f"{self._base_url}/{config.voice}/stream-input?model_id={model_id}&output_format={output_fmt}"
        ws = await self._ws_connector(url, {"xi-api-key": self._api_key})
        # Send BOS initialization frame with voice_settings + extra_params passthrough
        voice_settings: dict[str, Any] = {
            "stability": float(config.extra_params.get("stability", 0.5)),
            "similarity_boost": float(config.extra_params.get("similarity_boost", 0.75)),
            "speed": config.speed,
        }
        if "style" in config.extra_params:
            voice_settings["style"] = float(config.extra_params["style"])
        if "use_speaker_boost" in config.extra_params:
            voice_settings["use_speaker_boost"] = bool(config.extra_params["use_speaker_boost"])
        await ws.send(
            json.dumps(
                {
                    "text": " ",
                    "voice_settings": voice_settings,
                    "xi_api_key": self._api_key,
                }
            )
        )
        return _ElevenLabsSession(ws, config)


# ---------------------------------------------------------------------------
# 2. Cartesia Sonic Native Bidirectional Provider
# ---------------------------------------------------------------------------
class _CartesiaSession(BidirectionalSession):
    def __init__(self, ws: WebSocketClient, config: TTSRequestConfig, model_id: str) -> None:
        self._ws = ws
        self._config = config
        self._model_id = model_id
        self._context_id = f"ctx-{uuid.uuid4().hex[:12]}"
        self._closed = False
        self._cancelled = False

    async def send_text(self, delta: str) -> None:
        if self._closed or self._cancelled:
            return
        encoding = "pcm_mulaw" if self._config.audio_format == AudioFormat.MULAW_8KHZ else "pcm_s16le"
        voice_obj: dict[str, Any] = {"mode": "id", "id": self._config.voice}
        controls: dict[str, Any] = {}
        emotion = self._config.emotion or self._config.extra_params.get("emotion")
        if emotion:
            controls["emotion"] = emotion if isinstance(emotion, list) else [str(emotion)]
        if self._config.speed != 1.0:
            controls["speed"] = "fast" if self._config.speed > 1.15 else ("slow" if self._config.speed < 0.85 else "normal")
        if controls:
            voice_obj["__experimental_controls"] = controls
        await self._ws.send(
            json.dumps(
                {
                    "model_id": self._model_id,
                    "transcript": delta,
                    "voice": voice_obj,
                    "context_id": self._context_id,
                    "continue": True,
                    "add_timestamps": self._config.enable_word_timestamps,
                    "output_format": {
                        "container": "raw",
                        "encoding": encoding,
                        "sample_rate": self._config.audio_format.sample_rate,
                    },
                }
            )
        )

    async def end_input(self) -> None:
        if self._closed or self._cancelled:
            return
        await self._ws.send(
            json.dumps(
                {
                    "model_id": self._model_id,
                    "transcript": "",
                    "voice": {"mode": "id", "id": self._config.voice},
                    "context_id": self._context_id,
                    "continue": False,
                }
            )
        )

    async def receive_frames(self) -> AsyncIterator[AudioFrame]:
        seq = 0
        while not self._closed and not self._cancelled:
            try:
                raw = await self._ws.recv()
            except Exception as exc:
                if self._closed or self._cancelled or _is_ws_closed_error(exc):
                    break
                raise ProviderExecutionError(f"Cartesia WS recv error: {exc}") from exc
            payload = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
            msg_type = payload.get("type")
            if msg_type == "done":
                break
            if msg_type == "error":
                raise ProviderExecutionError(f"Cartesia error: {payload.get('error')}")
            if msg_type == "chunk" and payload.get("data"):
                yield AudioFrame(
                    data=base64.b64decode(payload["data"]),
                    audio_format=self._config.audio_format,
                    sequence=seq,
                    provider="cartesia_sonic",
                    mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                )
                seq += 1
            elif msg_type == "timestamps" and payload.get("word_timestamps"):
                wt = payload["word_timestamps"]
                ts_list = [
                    WordTimestamp(word=w, start_ms=float(s) * 1000.0, end_ms=float(e) * 1000.0)
                    for w, s, e in zip(wt.get("words", []), wt.get("start", []), wt.get("end", []))
                ]
                if ts_list:
                    yield AudioFrame(
                        data=b"",
                        audio_format=self._config.audio_format,
                        sequence=seq,
                        timestamps=ts_list,
                        provider="cartesia_sonic",
                        mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                    )
                    seq += 1

    async def cancel(self) -> None:
        self._cancelled = True
        if not self._closed:
            try:
                await self._ws.send(json.dumps({"context_id": self._context_id, "cancel": True}))
            except Exception:
                pass
        await self.close()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._ws.close()


class CartesiaSonicProvider(BaseTTSProvider):
    """Cartesia Sonic WebSocket bidirectional streaming adapter."""

    name = "cartesia_sonic"
    capabilities = ProviderCapabilities(
        streaming_text_input=True,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=True,
        supported_audio_formats=(
            AudioFormat.PCM_16KHZ_16BIT,
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.PCM_44KHZ_16BIT,
            AudioFormat.MULAW_8KHZ,
        ),
        max_text_length=10000,
    )

    def __init__(
        self,
        api_key: str,
        default_model: str = "sonic-2",
        ws_url: str = "wss://api.cartesia.ai/tts/websocket",
        ws_connector: WebSocketConnector | None = None,
    ) -> None:
        self._api_key = api_key
        self._default_model = default_model
        self._ws_url = ws_url
        self._ws_connector = ws_connector or _default_ws_connect

    async def open_bidirectional_session(self, config: TTSRequestConfig) -> BidirectionalSession:
        self.validate_config(config)
        ws = await self._ws_connector(
            f"{self._ws_url}?api_key={self._api_key}&cartesia_version=2025-04-16",
            {"X-API-Key": self._api_key},
        )
        return _CartesiaSession(ws, config, config.model or self._default_model)


# ---------------------------------------------------------------------------
# 3. Volcengine / Doubao Seed-TTS Bidirectional Provider (火山引擎豆包双向流 v3)
# ---------------------------------------------------------------------------
class _VolcengineSession(BidirectionalSession):
    def __init__(
        self,
        ws: WebSocketClient,
        config: TTSRequestConfig,
        app_id: str,
        *,
        binary_protocol: bool = True,
    ) -> None:
        self._ws = ws
        self._config = config
        self._app_id = app_id
        self._session_id = uuid.uuid4().hex
        self._binary_protocol = binary_protocol
        self._closed = False
        self._cancelled = False

    async def send_text(self, delta: str) -> None:
        if self._closed or self._cancelled:
            return
        if self._binary_protocol:
            frame = encode_volcengine_frame(
                VOLC_EVENT_TASK_REQUEST,
                {"req_params": {"text": delta}},
                session_id=self._session_id,
            )
            await self._ws.send(frame)
        else:
            await self._ws.send(
                json.dumps(
                    {
                        "event": "TaskRequest",
                        "session_id": self._session_id,
                        "req_params": {"text": delta},
                    }
                )
            )

    async def end_input(self) -> None:
        if self._closed or self._cancelled:
            return
        if self._binary_protocol:
            frame = encode_volcengine_frame(
                VOLC_EVENT_FINISH_SESSION, {}, session_id=self._session_id
            )
            await self._ws.send(frame)
        else:
            await self._ws.send(json.dumps({"event": "FinishSession", "session_id": self._session_id}))

    async def receive_frames(self) -> AsyncIterator[AudioFrame]:
        seq = 0
        while not self._closed and not self._cancelled:
            try:
                raw = await self._ws.recv()
            except Exception as exc:
                if self._closed or self._cancelled or _is_ws_closed_error(exc):
                    break
                raise ProviderExecutionError(f"Volcengine WS recv error: {exc}") from exc
            if isinstance(raw, bytes):
                if self._binary_protocol:
                    decoded = decode_volcengine_frame(raw)
                    if decoded["msg_type"] == "error" or decoded["event"] in (
                        VOLC_EVENT_SESSION_FAILED,
                        VOLC_EVENT_CONNECTION_FAILED,
                    ):
                        raise ProviderExecutionError(
                            f"Volcengine error: {decoded.get('message') or decoded.get('payload')}"
                        )
                    if decoded["event"] == VOLC_EVENT_SESSION_FINISHED:
                        break
                    if decoded["msg_type"] == "audio" and decoded.get("audio"):
                        yield AudioFrame(
                            data=decoded["audio"],
                            audio_format=self._config.audio_format,
                            sequence=seq,
                            provider="volcengine_doubao",
                            mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                        )
                        seq += 1
                    elif decoded["msg_type"] == "json" and self._config.enable_word_timestamps:
                        jpayload = decoded.get("payload") or {}
                        words = jpayload.get("words") or jpayload.get("res_params", {}).get("words") or []
                        ts_list: list[WordTimestamp] = []
                        for w in words:
                            w_text = str(w.get("word") or w.get("text") or "")
                            if not w_text:
                                continue
                            if "startTime" in w or "endTime" in w:
                                st = float(w.get("startTime", 0.0)) * 1000.0
                                ed = float(w.get("endTime", 0.0)) * 1000.0
                            else:
                                st = float(w.get("start_ms", w.get("begin_time", 0.0)))
                                ed = float(w.get("end_ms", w.get("end_time", 0.0)))
                            ts_list.append(WordTimestamp(word=w_text, start_ms=st, end_ms=ed))
                        if ts_list:
                            yield AudioFrame(
                                data=b"",
                                audio_format=self._config.audio_format,
                                sequence=seq,
                                timestamps=ts_list,
                                provider="volcengine_doubao",
                                mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                            )
                            seq += 1
                    continue
                yield AudioFrame(
                    data=raw,
                    audio_format=self._config.audio_format,
                    sequence=seq,
                    provider="volcengine_doubao",
                    mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                )
                seq += 1
                continue

            payload = json.loads(raw)
            event = payload.get("event")
            if event in ("SessionFinished", "ConnectionFinished"):
                break
            if event == "SessionFailed":
                raise ProviderExecutionError(f"Volcengine error: {payload.get('message')}")
            audio_b64 = payload.get("data")
            if audio_b64:
                yield AudioFrame(
                    data=base64.b64decode(audio_b64),
                    audio_format=self._config.audio_format,
                    sequence=seq,
                    provider="volcengine_doubao",
                    mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                )
                seq += 1

    async def cancel(self) -> None:
        self._cancelled = True
        if not self._closed:
            try:
                if self._binary_protocol:
                    await self._ws.send(
                        encode_volcengine_frame(VOLC_EVENT_CANCEL_SESSION, {}, session_id=self._session_id)
                    )
                else:
                    await self._ws.send(
                        json.dumps({"event": "CancelSession", "session_id": self._session_id})
                    )
            except Exception:
                pass
        await self.close()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._ws.close()


class VolcengineBidirectionalProvider(BaseTTSProvider):
    """Volcengine (ByteDance) Doubao Seed-TTS bidirectional WebSocket adapter (v3 binary framing)."""

    name = "volcengine_doubao"
    capabilities = ProviderCapabilities(
        streaming_text_input=True,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=True,
        supported_audio_formats=(
            AudioFormat.PCM_16KHZ_16BIT,
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.MP3_24KHZ,
            AudioFormat.OGG_OPUS,
        ),
        max_text_length=4096,
    )

    def __init__(
        self,
        app_id: str,
        access_token: str,
        resource_id: str = "volc.service_type.10029",
        ws_url: str = "wss://openspeech.bytedance.com/api/v3/tts/bidirection",
        ws_connector: WebSocketConnector | None = None,
        binary_protocol: bool = True,
        send_start_connection: bool = True,
        wait_for_connection_started: bool = True,
        handshake_timeout_s: float = 10.0,
    ) -> None:
        self._app_id = app_id
        self._access_token = access_token
        self._resource_id = resource_id
        self._ws_url = ws_url
        self._ws_connector = ws_connector or _default_ws_connect
        self._binary_protocol = binary_protocol
        self._send_start_connection = send_start_connection
        self._wait_for_connection_started = wait_for_connection_started
        self._handshake_timeout_s = handshake_timeout_s

    async def open_bidirectional_session(self, config: TTSRequestConfig) -> BidirectionalSession:
        self.validate_config(config)
        headers = {
            "X-Api-App-Key": self._app_id,
            "X-Api-Access-Key": self._access_token,
            "X-Api-Resource-Id": self._resource_id,
            "X-Api-Connect-Id": uuid.uuid4().hex,
        }
        ws = await self._ws_connector(self._ws_url, headers)
        session = _VolcengineSession(ws, config, self._app_id, binary_protocol=self._binary_protocol)
        volc_fmt_map = {
            AudioFormat.PCM_16KHZ_16BIT: "pcm",
            AudioFormat.PCM_24KHZ_16BIT: "pcm",
            AudioFormat.MP3_24KHZ: "mp3",
            AudioFormat.OGG_OPUS: "ogg_opus",
        }
        audio_params: dict[str, Any] = {
            "format": volc_fmt_map.get(config.audio_format, "pcm"),
            "sample_rate": config.audio_format.sample_rate,
            "speech_rate": int((config.speed - 1.0) * 100),
            "enable_timestamp": config.enable_word_timestamps,
        }
        if config.pitch != 0.0:
            audio_params["pitch_rate"] = int(config.pitch * 100)
        emotion = config.emotion or config.extra_params.get("emotion")
        if emotion:
            audio_params["emotion"] = str(emotion)
        if "emotion_scale" in config.extra_params:
            audio_params["emotion_scale"] = float(config.extra_params["emotion_scale"])

        start_payload = {
            "req_params": {
                "speaker": config.voice,
                "audio_params": audio_params,
            }
        }
        if self._binary_protocol:
            if self._send_start_connection:
                await ws.send(encode_volcengine_frame(VOLC_EVENT_START_CONNECTION, {}))
                if self._wait_for_connection_started:
                    ack_raw = await asyncio.wait_for(ws.recv(), timeout=self._handshake_timeout_s)
                    if isinstance(ack_raw, bytes):
                        ack = decode_volcengine_frame(ack_raw)
                        if ack["msg_type"] == "error" or ack["event"] == VOLC_EVENT_CONNECTION_FAILED:
                            await ws.close()
                            raise ProviderExecutionError(f"Volcengine StartConnection failed: {ack}")
            await ws.send(
                encode_volcengine_frame(
                    VOLC_EVENT_START_SESSION, start_payload, session_id=session._session_id
                )
            )
        else:
            await ws.send(
                json.dumps({"event": "StartSession", "session_id": session._session_id, **start_payload})
            )
        return session


# ---------------------------------------------------------------------------
# 4. Alibaba DashScope CosyVoice Bidirectional Provider (阿里百炼 CosyVoice)
# ---------------------------------------------------------------------------
class _DashScopeSession(BidirectionalSession):
    def __init__(self, ws: WebSocketClient, config: TTSRequestConfig, task_id: str) -> None:
        self._ws = ws
        self._config = config
        self._task_id = task_id
        self._closed = False
        self._cancelled = False
        # DashScope `result-generated` emits cumulative `sentence.words` and may refine
        # `end_time` on the last word; track emitted count per `sentence.index` to prevent duplicates.
        self._emitted_words_per_sentence: dict[int, int] = {}

    async def send_text(self, delta: str) -> None:
        if self._closed or self._cancelled:
            return
        await self._ws.send(
            json.dumps(
                {
                    "header": {"action": "continue-task", "task_id": self._task_id, "streaming": "duplex"},
                    "payload": {"input": {"text": delta}},
                }
            )
        )

    async def end_input(self) -> None:
        if self._closed or self._cancelled:
            return
        await self._ws.send(
            json.dumps(
                {
                    "header": {"action": "finish-task", "task_id": self._task_id, "streaming": "duplex"},
                    "payload": {"input": {}},
                }
            )
        )

    async def receive_frames(self) -> AsyncIterator[AudioFrame]:
        seq = 0
        while not self._closed and not self._cancelled:
            try:
                raw = await self._ws.recv()
            except Exception as exc:
                if self._closed or self._cancelled or _is_ws_closed_error(exc):
                    break
                raise ProviderExecutionError(f"DashScope WS recv error: {exc}") from exc
            if isinstance(raw, bytes):
                yield AudioFrame(
                    data=raw,
                    audio_format=self._config.audio_format,
                    sequence=seq,
                    provider="dashscope_cosyvoice",
                    mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                )
                seq += 1
                continue
            payload = json.loads(raw)
            event = payload.get("header", {}).get("event")
            if event == "task-finished":
                break
            if event == "task-failed":
                raise ProviderExecutionError(f"DashScope error: {payload}")
            if event == "result-generated" and self._config.enable_word_timestamps:
                sentence = payload.get("payload", {}).get("output", {}).get("sentence", {})
                sent_idx = int(sentence.get("index", 0))
                words = sentence.get("words", [])
                prev_count = self._emitted_words_per_sentence.get(sent_idx, 0)
                ts_list: list[WordTimestamp] = []
                for w_idx in range(prev_count, len(words)):
                    w = words[w_idx]
                    w_text = str(w.get("text", ""))
                    if not w_text:
                        continue
                    st = float(w.get("begin_time", 0.0))
                    ed = float(w.get("end_time", 0.0))
                    ts_list.append(
                        WordTimestamp(word=w_text, start_ms=st, end_ms=ed, segment_index=sent_idx)
                    )
                if len(words) > prev_count:
                    self._emitted_words_per_sentence[sent_idx] = len(words)
                if ts_list:
                    yield AudioFrame(
                        data=b"",
                        audio_format=self._config.audio_format,
                        sequence=seq,
                        timestamps=ts_list,
                        provider="dashscope_cosyvoice",
                        mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                    )
                    seq += 1

    async def cancel(self) -> None:
        self._cancelled = True
        await self.close()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                await asyncio.wait_for(self._ws.close(), timeout=0.3)
            except Exception:
                pass


class DashScopeCosyVoiceProvider(BaseTTSProvider):
    """Alibaba Cloud DashScope CosyVoice v2 bidirectional WebSocket adapter."""

    name = "dashscope_cosyvoice"
    capabilities = ProviderCapabilities(
        streaming_text_input=True,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=True,
        supported_audio_formats=(
            AudioFormat.PCM_16KHZ_16BIT,
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.MP3_24KHZ,
            AudioFormat.WAV_24KHZ,
        ),
        max_text_length=2000,
    )

    def __init__(
        self,
        api_key: str,
        default_model: str = "cosyvoice-v2",
        ws_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/inference/",
        ws_connector: WebSocketConnector | None = None,
        wait_for_task_started: bool = True,
        handshake_timeout_s: float = 10.0,
    ) -> None:
        self._api_key = api_key
        self._default_model = default_model
        self._ws_url = ws_url
        self._ws_connector = ws_connector or _default_ws_connect
        self._wait_for_task_started = wait_for_task_started
        self._handshake_timeout_s = handshake_timeout_s

    async def open_bidirectional_session(self, config: TTSRequestConfig) -> BidirectionalSession:
        self.validate_config(config)
        ws = await self._ws_connector(self._ws_url, {"Authorization": f"bearer {self._api_key}"})
        task_id = uuid.uuid4().hex
        ds_fmt_map = {
            AudioFormat.PCM_16KHZ_16BIT: "pcm",
            AudioFormat.PCM_24KHZ_16BIT: "pcm",
            AudioFormat.MP3_24KHZ: "mp3",
            AudioFormat.WAV_24KHZ: "wav",
        }
        ds_params: dict[str, Any] = {
            "text_type": "PlainText",
            "voice": config.voice,
            "format": ds_fmt_map.get(config.audio_format, "pcm"),
            "sample_rate": config.audio_format.sample_rate,
            "rate": config.speed,
            "pitch": max(0.5, min(2.0, 1.0 + config.pitch)),
            "volume": max(0, min(100, int(config.volume * 50))),
            "word_timestamp_enabled": config.enable_word_timestamps,
        }
        if config.extra_params:
            for k, v in config.extra_params.items():
                if k not in ds_params:
                    ds_params[k] = v

        await ws.send(
            json.dumps(
                {
                    "header": {"action": "run-task", "task_id": task_id, "streaming": "duplex"},
                    "payload": {
                        "task_group": "audio",
                        "task": "tts",
                        "function": "SpeechSynthesizer",
                        "model": config.model or self._default_model,
                        "parameters": ds_params,
                        "input": {},
                    },
                }
            )
        )
        # DashScope requires waiting for `task-started` before sending `continue-task`
        if self._wait_for_task_started:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=self._handshake_timeout_s)
            except TimeoutError as exc:
                await ws.close()
                raise ProviderExecutionError("DashScope timed out waiting for task-started") from exc
            if isinstance(raw, str):
                ack = json.loads(raw)
                event = ack.get("header", {}).get("event")
                if event == "task-failed":
                    await ws.close()
                    raise ProviderExecutionError(f"DashScope handshake failed: {ack}")
                if event != "task-started":
                    await ws.close()
                    raise ProviderExecutionError(f"DashScope unexpected handshake event: {event}")
        return _DashScopeSession(ws, config, task_id)
