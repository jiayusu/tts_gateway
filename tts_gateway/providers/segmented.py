"""Segmented Streaming TTS Providers (Gateway segments text; provider streams audio per segment).

Supported mainstream vendors:
  - OpenAI TTS (gpt-4o-mini-tts / tts-1 / tts-1-hd)
  - Microsoft Azure AI Speech (REST SSML audio streaming)
  - MiniMax Speech-02 (T2A v2 HTTP SSE streaming)
  - Fish Audio / OpenAudio S1 (HTTP streaming)
"""

from __future__ import annotations

import asyncio
import html
import json
from collections.abc import AsyncIterator

import httpx

from ..base import BaseTTSProvider
from ..http_pool import SharedHTTPClientMixin
from ..types import (
    AudioFormat,
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    TTSRequestConfig,
)


# ---------------------------------------------------------------------------
# 1. OpenAI TTS Streaming Provider
# ---------------------------------------------------------------------------
class OpenAITTSProvider(SharedHTTPClientMixin, BaseTTSProvider):
    """OpenAI `/v1/audio/speech` HTTP chunked streaming adapter."""

    name = "openai_tts"
    capabilities = ProviderCapabilities(
        streaming_text_input=False,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=False,
        supported_audio_formats=(
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.MP3_128KBPS,
            AudioFormat.OPUS_24KHZ,
            AudioFormat.WAV_24KHZ,
        ),
        max_text_length=4096,
    )

    _FORMAT_MAP = {
        AudioFormat.PCM_24KHZ_16BIT: "pcm",
        AudioFormat.MP3_128KBPS: "mp3",
        AudioFormat.OPUS_24KHZ: "opus",
        AudioFormat.WAV_24KHZ: "wav",
    }

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini-tts",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
        self._init_http_pool(timeout_s=timeout_s, client=client)

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        payload: dict[str, object] = {
            "model": config.model or self._default_model,
            "voice": config.voice,
            "input": text,
            "response_format": self._FORMAT_MAP[config.audio_format],
            "speed": config.speed,
        }
        instructions = config.extra_params.get("instructions") or (
            f"Speak in a {config.emotion} tone." if config.emotion else None
        )
        if instructions:
            payload["instructions"] = str(instructions)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        client = self._get_http_client()
        try:
            async with client.stream(
                "POST", f"{self._base_url}/audio/speech", headers=headers, json=payload
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise ProviderExecutionError(
                        f"OpenAI TTS HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')}"
                    )
                seq = 0
                async for chunk in resp.aiter_bytes(chunk_size=config.chunk_size_bytes):
                    if cancel_event.is_set():
                        break
                    if chunk:
                        yield AudioFrame(
                            data=chunk,
                            audio_format=config.audio_format,
                            sequence=seq,
                            provider=self.name,
                            mode=ProviderMode.SEGMENTED_STREAMING,
                        )
                        seq += 1
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"OpenAI TTS transport error: {exc}") from exc


# ---------------------------------------------------------------------------
# 2. Microsoft Azure AI Speech Streaming Provider
# ---------------------------------------------------------------------------
class AzureSpeechTTSProvider(SharedHTTPClientMixin, BaseTTSProvider):
    """Azure AI Speech REST SSML streaming adapter (XML-escaped against SSML injection)."""

    name = "azure_speech"
    capabilities = ProviderCapabilities(
        streaming_text_input=False,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=False,  # REST endpoint does not emit WordBoundary events (requires SDK/WS)
        supported_audio_formats=(
            AudioFormat.PCM_16KHZ_16BIT,
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.MP3_24KHZ,
            AudioFormat.OGG_OPUS,
            AudioFormat.WAV_24KHZ,
        ),
        max_text_length=3000,
    )

    _FORMAT_MAP = {
        AudioFormat.PCM_16KHZ_16BIT: "raw-16khz-16bit-mono-pcm",
        AudioFormat.PCM_24KHZ_16BIT: "raw-24khz-16bit-mono-pcm",
        AudioFormat.MP3_24KHZ: "audio-24khz-96kbitrate-mono-mp3",
        AudioFormat.OGG_OPUS: "ogg-24khz-16bit-mono-opus",
        AudioFormat.WAV_24KHZ: "riff-24khz-16bit-mono-pcm",
    }

    def __init__(
        self,
        subscription_key: str,
        region: str = "eastasia",
        endpoint: str | None = None,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._key = subscription_key
        self._endpoint = (
            endpoint or f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
        )
        self._init_http_pool(timeout_s=timeout_s, client=client)

    @staticmethod
    def build_ssml(
        text: str,
        *,
        language: str,
        voice: str,
        speed: float,
        pitch: float = 0.0,
        emotion: str | None = None,
    ) -> str:
        """Build XML-safe SSML document escaping all attribute and text values."""
        rate_pct = int((speed - 1.0) * 100)
        pitch_pct = int(pitch * 100)
        safe_lang = html.escape(language, quote=True)
        safe_voice = html.escape(voice, quote=True)
        safe_text = html.escape(text, quote=False)
        prosody = f'<prosody rate="{rate_pct:+d}%" pitch="{pitch_pct:+d}%">{safe_text}</prosody>'
        if emotion:
            safe_style = html.escape(emotion, quote=True)
            body = f'<mstts:express-as style="{safe_style}">{prosody}</mstts:express-as>'
            return (
                f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
                f'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="{safe_lang}">'
                f'<voice name="{safe_voice}">{body}</voice></speak>'
            )
        return (
            f'<speak version="1.0" xml:lang="{safe_lang}">'
            f'<voice name="{safe_voice}">{prosody}</voice></speak>'
        )

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        ssml = self.build_ssml(
            text,
            language=config.language,
            voice=config.voice,
            speed=config.speed,
            pitch=config.pitch,
            emotion=config.emotion or config.extra_params.get("emotion"),
        )
        headers = {
            "Ocp-Apim-Subscription-Key": self._key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": self._FORMAT_MAP[config.audio_format],
            "User-Agent": "unified-tts-gateway",
        }
        client = self._get_http_client()
        try:
            async with client.stream("POST", self._endpoint, headers=headers, content=ssml.encode("utf-8")) as resp:
                if resp.status_code >= 400:
                    raise ProviderExecutionError(f"Azure Speech HTTP {resp.status_code}")
                seq = 0
                async for chunk in resp.aiter_bytes(chunk_size=config.chunk_size_bytes):
                    if cancel_event.is_set():
                        break
                    if chunk:
                        yield AudioFrame(
                            data=chunk,
                            audio_format=config.audio_format,
                            sequence=seq,
                            provider=self.name,
                            mode=ProviderMode.SEGMENTED_STREAMING,
                        )
                        seq += 1
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"Azure Speech transport error: {exc}") from exc


# ---------------------------------------------------------------------------
# 3. MiniMax Speech-02 HTTP SSE Streaming Provider
# ---------------------------------------------------------------------------
class MiniMaxStreamingProvider(SharedHTTPClientMixin, BaseTTSProvider):
    """MiniMax T2A v2 (speech-02-turbo / speech-02-hd) HTTP SSE streaming adapter."""

    name = "minimax_speech"
    capabilities = ProviderCapabilities(
        streaming_text_input=False,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=False,
        supported_audio_formats=(
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.MP3_24KHZ,
            AudioFormat.WAV_24KHZ,
        ),
        max_text_length=5000,
    )

    def __init__(
        self,
        api_key: str,
        group_id: str,
        default_model: str = "speech-02-turbo",
        endpoint: str = "https://api.minimax.chat/v1/t2a_v2",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._group_id = group_id
        self._default_model = default_model
        self._endpoint = endpoint
        self._init_http_pool(timeout_s=timeout_s, client=client)

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        mm_fmt_map = {
            AudioFormat.PCM_24KHZ_16BIT: "pcm",
            AudioFormat.MP3_24KHZ: "mp3",
            AudioFormat.WAV_24KHZ: "wav",
        }
        voice_setting: dict[str, object] = {
            "voice_id": config.voice,
            "speed": config.speed,
            "vol": config.volume,
            "pitch": max(-12, min(12, int(config.pitch * 12))),
        }
        emotion = config.emotion or config.extra_params.get("emotion")
        if emotion:
            voice_setting["emotion"] = str(emotion)
        payload = {
            "model": config.model or self._default_model,
            "text": text,
            "stream": True,
            "voice_setting": voice_setting,
            "audio_setting": {
                "sample_rate": config.audio_format.sample_rate,
                "format": mm_fmt_map.get(config.audio_format, "pcm"),
            },
        }
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        client = self._get_http_client()
        try:
            async with client.stream(
                "POST", f"{self._endpoint}?GroupId={self._group_id}", headers=headers, json=payload
            ) as resp:
                if resp.status_code >= 400:
                    raise ProviderExecutionError(f"MiniMax HTTP {resp.status_code}")
                seq = 0
                async for line in resp.aiter_lines():
                    if cancel_event.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    data_obj = json.loads(line[5:].strip())
                    audio_hex = data_obj.get("data", {}).get("audio")
                    if audio_hex:
                        yield AudioFrame(
                            data=bytes.fromhex(audio_hex),
                            audio_format=config.audio_format,
                            sequence=seq,
                            provider=self.name,
                            mode=ProviderMode.SEGMENTED_STREAMING,
                        )
                        seq += 1
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"MiniMax transport error: {exc}") from exc


# ---------------------------------------------------------------------------
# 4. Fish Audio / OpenAudio S1 Streaming Provider
# ---------------------------------------------------------------------------
class FishAudioProvider(SharedHTTPClientMixin, BaseTTSProvider):
    """Fish Audio HTTP streaming adapter."""

    name = "fish_audio"
    capabilities = ProviderCapabilities(
        streaming_text_input=False,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=False,
        supported_audio_formats=(
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.MP3_128KBPS,
            AudioFormat.OPUS_24KHZ,
            AudioFormat.WAV_24KHZ,
        ),
        max_text_length=2000,
    )

    def __init__(
        self,
        api_key: str,
        endpoint: str = "https://api.fish.audio/v1/tts",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._init_http_pool(timeout_s=timeout_s, client=client)

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        fish_fmt_map = {
            AudioFormat.PCM_24KHZ_16BIT: "pcm",
            AudioFormat.MP3_128KBPS: "mp3",
            AudioFormat.OPUS_24KHZ: "opus",
            AudioFormat.WAV_24KHZ: "wav",
        }
        payload: dict[str, object] = {
            "text": text,
            "reference_id": config.voice,
            "format": fish_fmt_map.get(config.audio_format, "pcm"),
            "streaming": True,
            "prosody": {"speed": config.speed, "volume": config.volume},
        }
        if config.extra_params:
            for k, v in config.extra_params.items():
                if k not in payload:
                    payload[k] = v
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        client = self._get_http_client()
        try:
            async with client.stream("POST", self._endpoint, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    raise ProviderExecutionError(f"Fish Audio HTTP {resp.status_code}")
                seq = 0
                async for chunk in resp.aiter_bytes(chunk_size=config.chunk_size_bytes):
                    if cancel_event.is_set():
                        break
                    if chunk:
                        yield AudioFrame(
                            data=chunk,
                            audio_format=config.audio_format,
                            sequence=seq,
                            provider=self.name,
                            mode=ProviderMode.SEGMENTED_STREAMING,
                        )
                        seq += 1
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"Fish Audio transport error: {exc}") from exc
