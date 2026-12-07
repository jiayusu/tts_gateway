"""Unified adapter for containerized Open-Source TTS microservices.

Every open-source model (CosyVoice, Fish Speech, F5-TTS, GPT-SoVITS, IndexTTS,
ChatTTS, Spark-TTS, MeloTTS, Kokoro, Orpheus, Chatterbox, Sesame CSM, Dia, XTTS-v2,
Piper) runs in its own isolated Docker container exposing the standard internal contract:
  - POST /synthesize/stream  (chunked audio stream, when streaming_audio_output=True)
  - POST /synthesize/batch   (complete audio payload, when streaming_audio_output=False)
  - GET  /health
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx

from ..base import BaseTTSProvider
from ..catalog.loader import ProviderCatalogEntry
from ..types import (
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    TTSRequestConfig,
)


class OpenSourceWorkerProvider(BaseTTSProvider):
    """Calls an isolated Dockerized OSS TTS worker over the unified internal HTTP protocol."""

    def __init__(
        self,
        name: str,
        worker_url: str,
        capabilities: ProviderCapabilities,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.capabilities = capabilities
        self._worker_url = worker_url.rstrip("/")
        self._timeout_s = timeout_s
        self._external_client = client

    @classmethod
    def from_catalog_entry(
        cls,
        entry: ProviderCatalogEntry,
        worker_url: str,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> OpenSourceWorkerProvider:
        return cls(
            name=entry.id,
            worker_url=worker_url,
            capabilities=entry.capabilities,
            timeout_s=timeout_s,
            client=client,
        )

    def _build_payload(self, text: str, config: TTSRequestConfig) -> dict:
        payload = {
            "text": text,
            "voice": config.voice,
            "model": config.model,
            "audio_format": config.audio_format.value,
            "speed": config.speed,
            "language": config.language,
        }
        # Passthrough extended capabilities: reference_audio, emotion, ssml, etc.
        if config.extra_params:
            payload["extra_body"] = dict(config.extra_params)
        return payload

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
        try:
            async with client.stream(
                "POST",
                f"{self._worker_url}/synthesize/stream",
                json=self._build_payload(text, config),
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise ProviderExecutionError(
                        f"OSS Worker '{self.name}' HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')}"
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
            raise ProviderExecutionError(f"OSS Worker '{self.name}' transport error: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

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
                f"{self._worker_url}/synthesize/batch",
                json=self._build_payload(text, config),
            )
            if resp.status_code >= 400:
                raise ProviderExecutionError(f"OSS Worker '{self.name}' HTTP {resp.status_code}: {resp.text}")
            return AudioFrame(
                data=resp.content,
                audio_format=config.audio_format,
                sequence=0,
                provider=self.name,
                mode=ProviderMode.BATCH,
            )
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"OSS Worker '{self.name}' transport error: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()
