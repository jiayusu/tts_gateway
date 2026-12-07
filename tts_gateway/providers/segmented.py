"""Segmented Streaming TTS Providers (Gateway segments text; provider streams audio per segment).

Supported mainstream vendors:
  - OpenAI TTS (gpt-4o-mini-tts / tts-1 / tts-1-hd)
  - Microsoft Azure AI Speech (REST SSML audio streaming)
  - MiniMax Speech-02 (T2A v2 HTTP SSE streaming)
  - Fish Audio / OpenAudio S1 (HTTP streaming)
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from ..base import BaseTTSProvider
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
class OpenAITTSProvider(BaseTTSProvider):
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
        self._timeout_s = timeout_s
        self._external_client = client

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        payload = {
            "model": config.model or self._default_model,
            "voice": config.voice,
            "input": text,
            "response_format": self._FORMAT_MAP[config.audio_format],
            "speed": config.speed,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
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
        finally:
            if owns_client:
                await client.aclose()


# ---------------------------------------------------------------------------
# 2. Microsoft Azure AI Speech Streaming Provider
# ---------------------------------------------------------------------------
class AzureSpeechTTSProvider(BaseTTSProvider):
    """Azure AI Speech REST SSML streaming adapter."""

    name = "azure_speech"
    capabilities = ProviderCapabilities(
        streaming_text_input=False,
        streaming_audio_output=True,
        cancel=True,
        word_timestamps=True,  # Available via Azure SDK / WebSocket WordBoundary events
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
        self._timeout_s = timeout_s
        self._external_client = client

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        rate_pct = int((config.speed - 1.0) * 100)
        escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        ssml = (
            f"<speak version='1.0' xml:lang='{config.language}'>"
            f"<voice name='{config.voice}'>"
            f"<prosody rate='{rate_pct:+d}%'>{escaped}</prosody>"
            f"</voice></speak>"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": self._key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": self._FORMAT_MAP[config.audio_format],
            "User-Agent": "unified-tts-gateway",
        }
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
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
        finally:
            if owns_client:
                await client.aclose()


# ---------------------------------------------------------------------------
# 3. MiniMax Speech-02 HTTP SSE Streaming Provider
# ---------------------------------------------------------------------------
class MiniMaxStreamingProvider(BaseTTSProvider):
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
        self._timeout_s = timeout_s
        self._external_client = client

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        payload = {
            "model": config.model or self._default_model,
            "text": text,
            "stream": True,
            "voice_setting": {"voice_id": config.voice, "speed": config.speed, "vol": config.volume},
            "audio_setting": {
                "sample_rate": config.audio_format.sample_rate,
                "format": "pcm" if config.audio_format.is_raw_pcm else "mp3",
            },
        }
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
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
        finally:
            if owns_client:
                await client.aclose()


# ---------------------------------------------------------------------------
# 4. Fish Audio / OpenAudio S1 Streaming Provider
# ---------------------------------------------------------------------------
class FishAudioProvider(BaseTTSProvider):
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
        self._timeout_s = timeout_s
        self._external_client = client

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        fmt = "pcm" if config.audio_format.is_raw_pcm else "mp3"
        payload = {"text": text, "reference_id": config.voice, "format": fmt, "streaming": True}
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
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
        finally:
            if owns_client:
                await client.aclose()
