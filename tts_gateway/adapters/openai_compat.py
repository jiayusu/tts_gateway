"""Config-driven OpenAICompatAdapter lighting up 20+ commercial & self-hosted OpenAI-compatible TTS services."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..base import BaseTTSProvider
from ..catalog.registry import ModelRecord, ProviderRecord
from ..types import (
    AudioFormat,
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    TTSRequestConfig,
)


class OpenAICompatAdapter(BaseTTSProvider):
    """Single reusable adapter for ANY provider implementing OpenAI `/v1/audio/speech`.

    Covers OpenAI, SiliconFlow, DeepInfra, Together AI, StepFun, Zhipu, Groq,
    Infinigence, Fireworks, RunPod, Kokoro-FastAPI, Edge-TTS-OpenAI, OpenedAI-Speech,
    vLLM/SGLang audio servers, etc. purely via config!
    """

    _FORMAT_MAP = {
        AudioFormat.PCM_24KHZ_16BIT: "pcm",
        AudioFormat.PCM_16KHZ_16BIT: "pcm",
        AudioFormat.MP3_128KBPS: "mp3",
        AudioFormat.MP3_24KHZ: "mp3",
        AudioFormat.OPUS_24KHZ: "opus",
        AudioFormat.OGG_OPUS: "opus",
        AudioFormat.WAV_24KHZ: "wav",
    }

    def __init__(
        self,
        name: str,
        base_url: str,
        default_model: str,
        capabilities: ProviderCapabilities,
        api_key: str = "",
        extra_headers: dict[str, str] | None = None,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.capabilities = capabilities
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
        self._api_key = api_key
        self._extra_headers = dict(extra_headers or {})
        self._timeout_s = timeout_s
        self._external_client = client

    @classmethod
    def from_catalog(
        cls,
        provider: ProviderRecord,
        model: ModelRecord,
        api_key: str = "",
        base_url_override: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> OpenAICompatAdapter:
        # Strip provider prefix when passing upstream model id if formatted as "provider/model"
        upstream_model = model.model_id.split("/", 1)[1] if "/" in model.model_id else model.model_id
        return cls(
            name=model.model_id,
            base_url=base_url_override or provider.base_url,
            default_model=upstream_model,
            capabilities=model.capabilities,
            api_key=api_key,
            client=client,
        )

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        payload: dict[str, Any] = {
            "model": config.model or self._default_model,
            "voice": config.voice,
            "input": text,
            "response_format": self._FORMAT_MAP.get(config.audio_format, "pcm"),
            "speed": config.speed,
        }
        if config.extra_params:
            payload["extra_body"] = dict(config.extra_params)

        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_s)
        try:
            async with client.stream(
                "POST", f"{self._base_url}/audio/speech", headers=headers, json=payload
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise ProviderExecutionError(
                        f"OpenAICompat '{self.name}' HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')}"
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
            raise ProviderExecutionError(f"OpenAICompat '{self.name}' transport error: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()
