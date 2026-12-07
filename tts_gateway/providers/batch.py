"""Batch TTS Providers (Gateway segments text; provider returns complete audio per segment).

Used as reliable fallback / self-hosted open-source model adapters:
  - Google Cloud Text-to-Speech (REST v1/text:synthesize)
  - Local / Open-Source Batch HTTP Provider (Kokoro / ChatTTS / F5-TTS / Edge-TTS)
"""

from __future__ import annotations

import asyncio
import base64

import httpx

from ..base import BaseTTSProvider
from ..types import (
    AudioFormat,
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    TTSRequestConfig,
    WordTimestamp,
)


class GoogleCloudTTSBatchProvider(BaseTTSProvider):
    """Google Cloud TTS REST batch adapter (Chirp 3 / Journey / Neural2 / WaveNet)."""

    name = "google_cloud_tts"
    capabilities = ProviderCapabilities(
        streaming_text_input=False,
        streaming_audio_output=False,
        cancel=False,
        word_timestamps=True,
        supported_audio_formats=(
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.MP3_128KBPS,
            AudioFormat.OGG_OPUS,
            AudioFormat.MULAW_8KHZ,
        ),
        max_text_length=5000,
    )

    _ENCODING_MAP = {
        AudioFormat.PCM_24KHZ_16BIT: "LINEAR16",
        AudioFormat.MP3_128KBPS: "MP3",
        AudioFormat.OGG_OPUS: "OGG_OPUS",
        AudioFormat.MULAW_8KHZ: "MULAW",
    }

    def __init__(
        self,
        api_key: str,
        endpoint: str = "https://texttospeech.googleapis.com/v1/text:synthesize",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._timeout_s = timeout_s
        self._external_client = client

    async def synthesize_batch(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AudioFrame:
        self.validate_config(config)
        if cancel_event.is_set():
            return AudioFrame(data=b"", audio_format=config.audio_format, sequence=0, provider=self.name)
        payload = {
            "input": {"text": text},
            "voice": {"languageCode": config.language, "name": config.voice},
            "audioConfig": {
                "audioEncoding": self._ENCODING_MAP[config.audio_format],
                "sampleRateHertz": config.audio_format.sample_rate,
                "speakingRate": config.speed,
            },
        }
        if config.enable_word_timestamps:
            payload["enableTimePointing"] = ["SSML_MARK"]

        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
        try:
            resp = await client.post(f"{self._endpoint}?key={self._api_key}", json=payload)
            if resp.status_code >= 400:
                raise ProviderExecutionError(f"Google Cloud TTS HTTP {resp.status_code}: {resp.text}")
            body = resp.json()
            audio_bytes = base64.b64decode(body.get("audioContent", ""))
            timestamps = [
                WordTimestamp(
                    word=tp.get("markName", ""),
                    start_ms=float(tp.get("timeSeconds", 0.0)) * 1000.0,
                    end_ms=float(tp.get("timeSeconds", 0.0)) * 1000.0,
                )
                for tp in body.get("timepoints", [])
            ]
            return AudioFrame(
                data=audio_bytes,
                audio_format=config.audio_format,
                sequence=0,
                timestamps=timestamps,
                provider=self.name,
                mode=ProviderMode.BATCH,
            )
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"Google Cloud TTS transport error: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()


class LocalBatchTTSProvider(BaseTTSProvider):
    """Generic local / open-source batch TTS HTTP adapter (Kokoro, ChatTTS, F5-TTS, Edge-TTS)."""

    name = "local_batch_tts"
    capabilities = ProviderCapabilities(
        streaming_text_input=False,
        streaming_audio_output=False,
        cancel=False,
        word_timestamps=False,
        supported_audio_formats=(
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.WAV_24KHZ,
            AudioFormat.MP3_24KHZ,
        ),
        max_text_length=500,
    )

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8080/tts",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._timeout_s = timeout_s
        self._external_client = client

    async def synthesize_batch(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AudioFrame:
        self.validate_config(config)
        if cancel_event.is_set():
            return AudioFrame(data=b"", audio_format=config.audio_format, sequence=0, provider=self.name)
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
        try:
            resp = await client.post(
                self._endpoint,
                json={
                    "text": text,
                    "voice": config.voice,
                    "format": config.audio_format.value,
                    "speed": config.speed,
                },
            )
            if resp.status_code >= 400:
                raise ProviderExecutionError(f"Local Batch TTS HTTP {resp.status_code}")
            return AudioFrame(
                data=resp.content,
                audio_format=config.audio_format,
                sequence=0,
                provider=self.name,
                mode=ProviderMode.BATCH,
            )
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"Local Batch TTS transport error: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()
