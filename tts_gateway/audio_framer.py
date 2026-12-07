"""Fixed-duration PCM frame alignment (e.g. 20ms) and real-time playback clock pacing."""

from __future__ import annotations

import asyncio
import time

from .types import AudioFormat


class PCMFrameAligner:
    """Re-frames arbitrary upstream PCM/mu-law chunks into exact fixed-duration frames.

    Example:
      - PCM 24kHz 16-bit mono @ 20ms -> exact 960 bytes/frame
      - PCM 16kHz 16-bit mono @ 20ms -> exact 640 bytes/frame
      - mu-law 8kHz mono @ 20ms      -> exact 160 bytes/frame
    """

    def __init__(self, audio_format: AudioFormat, frame_duration_ms: int = 20) -> None:
        if not audio_format.is_raw_pcm:
            raise ValueError(f"PCMFrameAligner requires raw PCM/mu-law format, got {audio_format.value}")
        if frame_duration_ms <= 0:
            raise ValueError("frame_duration_ms must be positive")
        self.audio_format = audio_format
        self.frame_duration_ms = frame_duration_ms
        self.frame_bytes = audio_format.frame_size_bytes(frame_duration_ms)
        self._buf = bytearray()
        self.emitted_ms = 0.0

    def push(self, data: bytes) -> list[tuple[bytes, float]]:
        """Append raw bytes and return a list of `(exact_frame_bytes, start_offset_ms)`."""
        if not data:
            return []
        self._buf.extend(data)
        out: list[tuple[bytes, float]] = []
        while len(self._buf) >= self.frame_bytes:
            chunk = bytes(self._buf[: self.frame_bytes])
            del self._buf[: self.frame_bytes]
            out.append((chunk, self.emitted_ms))
            self.emitted_ms += self.frame_duration_ms
        return out

    def flush(self, *, pad_silence: bool = True) -> tuple[bytes, float] | None:
        """Flush any trailing partial frame (optionally zero-padded to exact frame_bytes)."""
        if not self._buf:
            return None
        if pad_silence and len(self._buf) < self.frame_bytes:
            pad_len = self.frame_bytes - len(self._buf)
            self._buf.extend(self.audio_format.silence_byte * pad_len)
        chunk = bytes(self._buf)
        self._buf.clear()
        offset = self.emitted_ms
        self.emitted_ms += self.frame_duration_ms
        return chunk, offset


class RealtimePacer:
    """Monotonic-clock pacer emitting audio frames at 1.0x real-time playback speed.

    Allows an initial burst (`burst_frames`, default 2 = 40ms jitter buffer prefill)
    before throttling subsequent frames to wall-clock cadence, and aborts immediately
    when `cancel_event` is triggered (barge-in).
    """

    def __init__(self, *, burst_frames: int = 2) -> None:
        self._burst_frames = max(0, burst_frames)
        self._frames_sent = 0
        self._origin: float | None = None
        self._scheduled_ms = 0.0

    async def pace(self, frame_duration_ms: float, cancel_event: asyncio.Event) -> None:
        if frame_duration_ms <= 0 or cancel_event.is_set():
            return
        if self._origin is None:
            self._origin = time.perf_counter()
        self._frames_sent += 1
        if self._frames_sent <= self._burst_frames:
            self._scheduled_ms += frame_duration_ms
            return
        target_time = self._origin + (self._scheduled_ms / 1000.0)
        self._scheduled_ms += frame_duration_ms
        delay = target_time - time.perf_counter()
        if delay > 0:
            try:
                await asyncio.wait_for(cancel_event.wait(), timeout=delay)
            except TimeoutError:
                pass
