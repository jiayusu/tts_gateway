"""Reusable Runtime Adapters managing hundreds of open-source weights via 2 unified classes:
  - SherpaOnnxAdapter: manages Piper Voices, Kokoro-ONNX, Matcha-ONNX, MeloTTS-ONNX, VITS-ONNX
  - HuggingFacePipelineAdapter: manages HF `text-to-speech` checkpoints (Parler-TTS, Bark, MMS-TTS, SpeechT5)

Both adapters cache loaded model runtimes (thread-safe lazy singleton per adapter) and convert
float32 waveforms into canonical s16le PCM or RIFF/WAVE bytes at the requested sample rate.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from ..base import BaseTTSProvider
from ..catalog.registry import ModelRecord
from ..transcoder import build_wav_header
from ..types import (
    AudioFormat,
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    TTSRequestConfig,
)

# Pluggable inference callbacks:
# - LocalSynthesisFn: (model_id, text, config) -> complete raw PCM/WAV bytes
# - LocalStreamSynthesisFn: (model_id, text, config, emit_chunk_cb) -> None
#   where emit_chunk_cb(chunk_bytes) returns False when synthesis is cancelled.
LocalSynthesisFn = Callable[[str, str, TTSRequestConfig], bytes]
LocalStreamSynthesisFn = Callable[[str, str, TTSRequestConfig, Callable[[bytes], bool]], None]


def float_audio_to_canonical_bytes(
    samples: Any,
    source_sample_rate: int,
    target_format: AudioFormat,
) -> bytes:
    """Convert a float32/float64 waveform into canonical s16le PCM or WAV with anti-aliased resampling.

    Uses `scipy.signal.resample_poly` (polyphase FIR anti-aliasing filter) when scipy is installed,
    and falls back to bandlimited FFT resampling in NumPy (never naive aliased linear interpolation).
    """
    import math
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    if arr.size == 0:
        return b""

    target_sr = target_format.sample_rate
    if source_sample_rate > 0 and source_sample_rate != target_sr:
        try:
            from scipy.signal import resample_poly  # type: ignore[import-not-found]

            g = math.gcd(int(source_sample_rate), int(target_sr))
            up = int(target_sr) // g
            down = int(source_sample_rate) // g
            arr = resample_poly(arr, up, down).astype(np.float32)
        except ImportError:
            # Bandlimited FFT resampling fallback (low-pass anti-aliased)
            new_len = max(1, int(round(arr.size * target_sr / source_sample_rate)))
            spec = np.fft.rfft(arr)
            target_bins = new_len // 2 + 1
            if target_bins <= spec.size:
                resized = spec[:target_bins]
            else:
                resized = np.zeros(target_bins, dtype=spec.dtype)
                resized[: spec.size] = spec
            arr = (np.fft.irfft(resized, n=new_len) * (new_len / arr.size)).astype(np.float32)

    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    if target_format == AudioFormat.WAV_24KHZ:
        return build_wav_header(sample_rate=target_sr, data_size=len(pcm16)) + pcm16
    return pcm16


class SherpaOnnxAdapter(BaseTTSProvider):
    """Single reusable adapter managing hundreds of Sherpa-ONNX / Piper CPU/edge voice packs.

    Supports TRUE callback-driven incremental streaming via `sherpa_onnx.OfflineTts.generate(..., callback=...)`
    or an injected `stream_synthesis_fn`, pushing audio chunks into the asyncio loop as soon as
    each phoneme/sentence slice is synthesized and aborting immediately on `cancel_event`.
    """

    def __init__(
        self,
        model_id: str,
        capabilities: ProviderCapabilities | None = None,
        model_dir: str | None = None,
        num_threads: int = 2,
        synthesis_fn: LocalSynthesisFn | None = None,
        stream_synthesis_fn: LocalStreamSynthesisFn | None = None,
    ) -> None:
        self.name = model_id
        self._model_id = model_id
        self._model_dir = model_dir
        self._num_threads = num_threads
        self._synthesis_fn = synthesis_fn
        self._stream_synthesis_fn = stream_synthesis_fn
        self._tts_lock = threading.Lock()
        self._cached_tts: Any = None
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
        num_threads: int = 2,
        synthesis_fn: LocalSynthesisFn | None = None,
        stream_synthesis_fn: LocalStreamSynthesisFn | None = None,
    ) -> SherpaOnnxAdapter:
        return cls(
            model_id=model.model_id,
            capabilities=model.capabilities,
            model_dir=model_dir,
            num_threads=num_threads,
            synthesis_fn=synthesis_fn,
            stream_synthesis_fn=stream_synthesis_fn,
        )

    def _get_or_load_tts(self) -> Any:
        if self._cached_tts is not None:
            return self._cached_tts
        with self._tts_lock:
            if self._cached_tts is not None:
                return self._cached_tts
            try:
                import sherpa_onnx  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ProviderExecutionError(
                    f"sherpa_onnx not installed for '{self._model_id}'. "
                    "Install sherpa-onnx or inject a custom synthesis_fn."
                ) from exc

            if not self._model_dir:
                raise ProviderExecutionError(
                    f"model_dir must be configured for live sherpa_onnx runtime ('{self._model_id}')."
                )
            mdir = Path(self._model_dir)
            onnx_files = list(mdir.glob("*.onnx"))
            tokens_file = mdir / "tokens.txt"
            if not onnx_files or not tokens_file.exists():
                raise ProviderExecutionError(
                    f"Invalid sherpa_onnx model_dir '{mdir}': expected *.onnx and tokens.txt"
                )
            data_dir = mdir / "espeak-ng-data"
            lexicon = mdir / "lexicon.txt"
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(onnx_files[0]),
                tokens=str(tokens_file),
                data_dir=str(data_dir) if data_dir.exists() else "",
                lexicon=str(lexicon) if lexicon.exists() else "",
            )
            tts_cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=vits_cfg,
                    num_threads=self._num_threads,
                    provider="cpu",
                )
            )
            self._cached_tts = sherpa_onnx.OfflineTts(tts_cfg)
            return self._cached_tts

    def _run_onnx(self, text: str, config: TTSRequestConfig) -> bytes:
        if self._synthesis_fn is not None:
            return self._synthesis_fn(self._model_id, text, config)
        tts = self._get_or_load_tts()
        sid = int(config.extra_params.get("speaker_id", 0))
        audio = tts.generate(text, sid=sid, speed=config.speed)
        return float_audio_to_canonical_bytes(audio.samples, int(audio.sample_rate), config.audio_format)

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)

        # Fallback path when legacy batch `synthesis_fn` is injected
        if self._synthesis_fn is not None and self._stream_synthesis_fn is None:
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
            return

        # True incremental streaming path via callback -> asyncio.Queue bridge
        loop = asyncio.get_running_loop()
        chunk_queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()

        def _push_chunk(chunk_bytes: bytes) -> bool:
            if cancel_event.is_set():
                return False
            if chunk_bytes:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, chunk_bytes)
            return True

        def _worker() -> None:
            try:
                if self._stream_synthesis_fn is not None:
                    self._stream_synthesis_fn(self._model_id, text, config, _push_chunk)
                else:
                    tts = self._get_or_load_tts()
                    sid = int(config.extra_params.get("speaker_id", 0))
                    sr = int(getattr(tts, "sample_rate", config.audio_format.sample_rate))

                    def _sherpa_cb(samples: Any, _progress: float) -> int:
                        if cancel_event.is_set():
                            return 0
                        pcm_chunk = float_audio_to_canonical_bytes(
                            samples, sr, AudioFormat.PCM_24KHZ_16BIT if config.audio_format == AudioFormat.WAV_24KHZ else config.audio_format
                        )
                        return 1 if _push_chunk(pcm_chunk) else 0

                    tts.generate(text, sid=sid, speed=config.speed, callback=_sherpa_cb)
            except Exception as exc:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

        worker_fut = loop.run_in_executor(None, _worker)
        seq = 0
        sent_wav_hdr = False
        try:
            while True:
                item = await chunk_queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                if cancel_event.is_set():
                    break
                data = item
                if config.audio_format == AudioFormat.WAV_24KHZ and not sent_wav_hdr:
                    sent_wav_hdr = True
                    if not data.startswith(b"RIFF"):
                        data = build_wav_header(sample_rate=config.audio_format.sample_rate) + data
                yield AudioFrame(
                    data=data,
                    audio_format=config.audio_format,
                    sequence=seq,
                    provider=self.name,
                    mode=ProviderMode.SEGMENTED_STREAMING,
                    metadata={"runtime": "sherpa_onnx", "model_id": self._model_id, "streaming": "callback"},
                )
                seq += 1
        finally:
            await worker_fut


class HuggingFacePipelineAdapter(BaseTTSProvider):
    """Single reusable adapter for Hugging Face `pipeline('text-to-speech')` checkpoints.

    Caches the loaded HF pipeline in memory (lazy thread-safe singleton) and resamples
    float waveforms into canonical s16le PCM or WAV bytes.
    """

    def __init__(
        self,
        model_id: str,
        hf_repo_id: str,
        capabilities: ProviderCapabilities | None = None,
        device: str | int | None = None,
        synthesis_fn: LocalSynthesisFn | None = None,
    ) -> None:
        self.name = model_id
        self._hf_repo_id = hf_repo_id
        self._device = device
        self._synthesis_fn = synthesis_fn
        self._pipe_lock = threading.Lock()
        self._cached_pipe: Any = None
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
        device: str | int | None = None,
        synthesis_fn: LocalSynthesisFn | None = None,
    ) -> HuggingFacePipelineAdapter:
        return cls(
            model_id=model.model_id,
            hf_repo_id=model.source_repo or model.model_id,
            capabilities=model.capabilities,
            device=device,
            synthesis_fn=synthesis_fn,
        )

    def _get_or_load_pipeline(self) -> Any:
        if self._cached_pipe is not None:
            return self._cached_pipe
        with self._pipe_lock:
            if self._cached_pipe is not None:
                return self._cached_pipe
            try:
                from transformers import pipeline  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ProviderExecutionError(
                    f"transformers not installed for '{self._hf_repo_id}'. "
                    "Install transformers or inject a custom synthesis_fn."
                ) from exc
            kwargs: dict[str, Any] = {"model": self._hf_repo_id}
            if self._device is not None:
                kwargs["device"] = self._device
            self._cached_pipe = pipeline("text-to-speech", **kwargs)
            return self._cached_pipe

    def _run_pipeline(self, text: str, config: TTSRequestConfig) -> bytes:
        if self._synthesis_fn is not None:
            return self._synthesis_fn(self._hf_repo_id, text, config)
        pipe = self._get_or_load_pipeline()
        out = pipe(text)
        audio_arr = out["audio"]
        sr = int(out.get("sampling_rate", config.audio_format.sample_rate))
        return float_audio_to_canonical_bytes(audio_arr, sr, config.audio_format)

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
