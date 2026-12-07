"""Sandbox mock providers simulating all 3 tiers with valid PCM audio, timestamps, latency, and fault injection."""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import AsyncIterator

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


def synthesize_pcm_tone(num_samples: int, sample_rate: int = 24000, freq_hz: float = 440.0) -> bytes:
    """Generate genuine 16-bit signed little-endian PCM sine wave audio bytes."""
    frames = bytearray()
    for i in range(num_samples):
        val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        frames.extend(struct.pack("<h", val))
    return bytes(frames)


class _MockBidirectionalSession(BidirectionalSession):
    def __init__(
        self,
        provider_name: str,
        config: TTSRequestConfig,
        first_chunk_delay_s: float,
        fail_after_deltas: int | None,
    ) -> None:
        self._provider_name = provider_name
        self._config = config
        self._first_chunk_delay_s = first_chunk_delay_s
        self._fail_after_deltas = fail_after_deltas
        self._queue: asyncio.Queue[AudioFrame | Exception | None] = asyncio.Queue()
        self._delta_count = 0
        self._cancelled = False
        self._closed = False
        self.cancel_called = False
        self._elapsed_ms = 0.0

    async def send_text(self, delta: str) -> None:
        if self._cancelled or self._closed:
            return
        self._delta_count += 1
        if self._fail_after_deltas is not None and self._delta_count > self._fail_after_deltas:
            await self._queue.put(ProviderExecutionError(f"{self._provider_name} simulated WS drop"))
            return
        await asyncio.sleep(self._first_chunk_delay_s)
        if self._cancelled:
            return
        pcm = synthesize_pcm_tone(240, sample_rate=self._config.audio_format.sample_rate)
        ts = []
        if self._config.enable_word_timestamps:
            ts.append(WordTimestamp(word=delta, start_ms=self._elapsed_ms, end_ms=self._elapsed_ms + 40.0))
        self._elapsed_ms += 40.0
        await self._queue.put(
            AudioFrame(
                data=pcm,
                audio_format=self._config.audio_format,
                sequence=self._delta_count - 1,
                timestamps=ts,
                provider=self._provider_name,
                mode=ProviderMode.NATIVE_BIDIRECTIONAL,
                metadata={"text_delta": delta},
            )
        )

    async def end_input(self) -> None:
        await self._queue.put(None)

    async def receive_frames(self) -> AsyncIterator[AudioFrame]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item

    async def cancel(self) -> None:
        self.cancel_called = True
        self._cancelled = True
        await self._queue.put(None)

    async def close(self) -> None:
        self._closed = True


class MockBidirectionalProvider(BaseTTSProvider):
    """Simulates a native bidirectional WebSocket TTS provider (lowest latency)."""

    def __init__(
        self,
        name: str = "mock_bidirectional",
        first_chunk_delay_s: float = 0.008,
        should_fail_handshake: bool = False,
        fail_after_deltas: int | None = None,
    ) -> None:
        self.name = name
        self._first_chunk_delay_s = first_chunk_delay_s
        self._should_fail_handshake = should_fail_handshake
        self._fail_after_deltas = fail_after_deltas
        self.last_session: _MockBidirectionalSession | None = None
        self.capabilities = ProviderCapabilities(
            streaming_text_input=True,
            streaming_audio_output=True,
            cancel=True,
            word_timestamps=True,
            supported_audio_formats=(
                AudioFormat.PCM_16KHZ_16BIT,
                AudioFormat.PCM_24KHZ_16BIT,
                AudioFormat.MP3_128KBPS,
            ),
            max_text_length=5000,
        )

    async def open_bidirectional_session(self, config: TTSRequestConfig) -> BidirectionalSession:
        self.validate_config(config)
        if self._should_fail_handshake:
            raise ProviderExecutionError(f"{self.name}: simulated 429 rate limit on WS handshake")
        session = _MockBidirectionalSession(
            self.name, config, self._first_chunk_delay_s, self._fail_after_deltas
        )
        self.last_session = session
        return session


class MockSegmentedStreamingProvider(BaseTTSProvider):
    """Simulates a segmented HTTP streaming TTS provider (best compatibility)."""

    def __init__(
        self,
        name: str = "mock_segmented",
        chunk_delay_s: float = 0.015,
        chunks_per_segment: int = 3,
        should_fail: bool = False,
        max_text_length: int = 200,
    ) -> None:
        self.name = name
        self._chunk_delay_s = chunk_delay_s
        self._chunks_per_segment = chunks_per_segment
        self._should_fail = should_fail
        self.received_segments: list[str] = []
        self.capabilities = ProviderCapabilities(
            streaming_text_input=False,
            streaming_audio_output=True,
            cancel=True,
            word_timestamps=False,
            supported_audio_formats=(
                AudioFormat.PCM_24KHZ_16BIT,
                AudioFormat.MP3_128KBPS,
                AudioFormat.OPUS_24KHZ,
            ),
            max_text_length=max_text_length,
        )

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        self.validate_config(config)
        if self._should_fail:
            raise ProviderExecutionError(f"{self.name}: simulated HTTP 503 service unavailable")
        self.received_segments.append(text)
        for idx in range(self._chunks_per_segment):
            await asyncio.sleep(self._chunk_delay_s)
            if cancel_event.is_set():
                break
            pcm = synthesize_pcm_tone(320, sample_rate=config.audio_format.sample_rate)
            yield AudioFrame(
                data=pcm,
                audio_format=config.audio_format,
                sequence=idx,
                provider=self.name,
                mode=ProviderMode.SEGMENTED_STREAMING,
                metadata={"segment_text": text},
            )


class MockBatchProvider(BaseTTSProvider):
    """Simulates a batch TTS provider (fallback tier; cancel=False)."""

    def __init__(
        self,
        name: str = "mock_batch",
        synthesis_delay_s: float = 0.04,
        should_fail: bool = False,
        max_text_length: int = 120,
    ) -> None:
        self.name = name
        self._synthesis_delay_s = synthesis_delay_s
        self._should_fail = should_fail
        self.received_segments: list[str] = []
        self.capabilities = ProviderCapabilities(
            streaming_text_input=False,
            streaming_audio_output=False,
            cancel=False,
            word_timestamps=True,
            supported_audio_formats=(
                AudioFormat.PCM_24KHZ_16BIT,
                AudioFormat.WAV_24KHZ,
            ),
            max_text_length=max_text_length,
        )

    async def synthesize_batch(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AudioFrame:
        self.validate_config(config)
        if self._should_fail:
            raise ProviderExecutionError(f"{self.name}: simulated batch failure")
        self.received_segments.append(text)
        await asyncio.sleep(self._synthesis_delay_s)
        # Produce a larger payload (~6000 bytes) so the gateway slices it into multiple AudioFrames
        pcm = synthesize_pcm_tone(3000, sample_rate=config.audio_format.sample_rate)
        ts = (
            [WordTimestamp(word=text, start_ms=0.0, end_ms=125.0)]
            if config.enable_word_timestamps
            else []
        )
        return AudioFrame(
            data=pcm,
            audio_format=config.audio_format,
            sequence=0,
            timestamps=ts,
            provider=self.name,
            mode=ProviderMode.BATCH,
            metadata={"segment_text": text},
        )
