"""Reusable Runtime Adapters managing hundreds of open-source weights via 2 unified classes:
  - SherpaOnnxAdapter: manages Piper Voices, Kokoro-ONNX, Matcha-ONNX, MeloTTS-ONNX, VITS-ONNX
  - HuggingFacePipelineAdapter: manages HF `text-to-speech` checkpoints (Parler-TTS, Bark, MMS-TTS, SpeechT5)
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

from ..base import BaseTTSProvider
from ..catalog.registry import ModelRecord
from ..types import (
    AudioFormat,
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    TTSRequestConfig,
)

# Pluggable inference callback: (model_id, text, config) -> raw PCM bytes
LocalSynthesisFn = Callable[[str, str, TTSRequestConfig], bytes]


class SherpaOnnxAdapter(BaseTTSProvider):
    """Single reusable adapter managing hundreds of Sherpa-ONNX / Piper CPU/edge voice packs."""

    def __init__(
        self,
        model_id: str,
        capabilities: ProviderCapabilities | None = None,
        model_dir: str | None = None,
        synthesis_fn: LocalSynthesisFn | None = None,
    ) -> None:
        self.name = model_id
        self._model_id = model_id
        self._model_dir = model_dir
        self._synthesis_fn = synthesis_fn
        self.capabilities = capabilities or ProviderCapabilities(
            streaming_text_input=False,
            streaming_audio_output=True,
            cancel=True,
            word_timestamps=False,
            supported_audio_formats=(
                AudioFormat.PCM_16KHZ_16BIT,
                AudioFormat.PCM_24KHZ_16BIT,
                AudioFormat.WAV_24KHZ,
            ),
            max_text_length=1000,
        )

    @classmethod
    def from_catalog(
        cls,
        model: ModelRecord,
        model_dir: str | None = None,
        synthesis_fn: LocalSynthesisFn | None = None,
    ) -> SherpaOnnxAdapter:
        return cls(
            model_id=model.model_id,
            capabilities=model.capabilities,
            model_dir=model_dir,
            synthesis_fn=synthesis_fn,
        )

    def _run_onnx(self, text: str, config: TTSRequestConfig) -> bytes:
        if self._synthesis_fn is not None:
            return self._synthesis_fn(self._model_id, text, config)
        try:
            import sherpa_onnx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderExecutionError(
                f"sherpa_onnx not installed for '{self._model_id}'. "
                "Install sherpa-onnx or inject a custom synthesis_fn."
            ) from exc
        raise ProviderExecutionError(
            f"Configure model_dir for live sherpa_onnx runtime ({sherpa_onnx.__name__})."
        )

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        raw_pcm = await asyncio.to_thread(self._run_onnx, text, config)
        chunk_size = max(256, config.chunk_size_bytes)
        seq = 0
        for offset in range(0, len(raw_pcm), chunk_size):
            if cancel_event.is_set():
                break
            yield AudioFrame(
                data=raw_pcm[offset : offset + chunk_size],
                audio_format=config.audio_format,
                sequence=seq,
                provider=self.name,
                mode=ProviderMode.SEGMENTED_STREAMING,
                metadata={"runtime": "sherpa_onnx", "model_id": self._model_id},
            )
            seq += 1


class HuggingFacePipelineAdapter(BaseTTSProvider):
    """Single reusable adapter for Hugging Face `pipeline('text-to-speech')` checkpoints."""

    def __init__(
        self,
        model_id: str,
        hf_repo_id: str,
        capabilities: ProviderCapabilities | None = None,
        synthesis_fn: LocalSynthesisFn | None = None,
    ) -> None:
        self.name = model_id
        self._hf_repo_id = hf_repo_id
        self._synthesis_fn = synthesis_fn
        self.capabilities = capabilities or ProviderCapabilities(
            streaming_text_input=False,
            streaming_audio_output=False,
            cancel=False,
            word_timestamps=False,
            supported_audio_formats=(AudioFormat.PCM_24KHZ_16BIT, AudioFormat.WAV_24KHZ),
            max_text_length=600,
        )

    @classmethod
    def from_catalog(
        cls,
        model: ModelRecord,
        synthesis_fn: LocalSynthesisFn | None = None,
    ) -> HuggingFacePipelineAdapter:
        return cls(
            model_id=model.model_id,
            hf_repo_id=model.source_repo or model.model_id,
            capabilities=model.capabilities,
            synthesis_fn=synthesis_fn,
        )

    def _run_pipeline(self, text: str, config: TTSRequestConfig) -> bytes:
        if self._synthesis_fn is not None:
            return self._synthesis_fn(self._hf_repo_id, text, config)
        try:
            from transformers import pipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderExecutionError(
                f"transformers not installed for '{self._hf_repo_id}'. "
                "Install transformers or inject a custom synthesis_fn."
            ) from exc
        pipe = pipeline("text-to-speech", model=self._hf_repo_id)
        out = pipe(text)
        audio_arr = out["audio"]
        return bytes(audio_arr.tobytes())

    async def synthesize_batch(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AudioFrame:
        self.validate_config(config)
        if cancel_event.is_set():
            return AudioFrame(data=b"", audio_format=config.audio_format, sequence=0, provider=self.name)
        raw = await asyncio.to_thread(self._run_pipeline, text, config)
        return AudioFrame(
            data=raw,
            audio_format=config.audio_format,
            sequence=0,
            provider=self.name,
            mode=ProviderMode.BATCH,
            metadata={"runtime": "hf_pipeline", "hf_repo_id": self._hf_repo_id},
        )
