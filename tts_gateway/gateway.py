"""Unified Duplex Streaming TTS Gateway supporting all 3 provider tiers, cancel, backpressure, and fallback."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from typing import Any

from .audio_framer import PCMFrameAligner, RealtimePacer
from .base import BaseTTSProvider, BidirectionalSession
from .lipsync import acoustic_viseme_from_pcm, timestamps_to_visemes
from .sanitizer import StreamingTextSanitizer
from .segmenter import SegmenterConfig, StreamingTextSegmenter
from .types import (
    AllProvidersFailedError,
    AudioFrame,
    ProviderExecutionError,
    ProviderMode,
    SessionMetrics,
    TTSRequestConfig,
    UnsupportedCapabilityError,
    WordTimestamp,
)

logger = logging.getLogger(__name__)

_EOF = object()

# Only transient / provider / capability errors should trigger automatic failover.
# Programming bugs (TypeError, KeyError, AttributeError, etc.) fail fast.
_FAILOVER_EXCEPTIONS = (
    UnsupportedCapabilityError,
    ProviderExecutionError,
    TimeoutError,
    OSError,
    ConnectionError,
)


def _force_put_sentinel(queue: asyncio.Queue[Any], sentinel: object) -> None:
    """Enqueue a terminal sentinel without deadlocking even when a bounded queue is full."""
    while True:
        try:
            queue.put_nowait(sentinel)
            return
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                return


@dataclass
class GatewayConfig:
    """Runtime settings for the UnifiedTTSGateway."""

    segmenter: SegmenterConfig | None = None
    max_prefetch_segments: int = 2
    batch_frame_size_bytes: int = 4096
    strict_word_timestamps: bool = False
    text_queue_maxsize: int = 256
    frame_queue_maxsize: int = 128
    segment_timeout_s: float = 30.0
    allow_midstream_fallback: bool = False  # Prevent mid-sentence voice/codec switch unless opted in


class UnifiedTTSSession:
    """Interactive duplex session: push text deltas in, pull continuous AudioFrames out.

    Usage:
        async with gateway.create_session(config, provider="elevenlabs", fallbacks=["openai", "local_batch"]) as session:
            await session.push_text("你好，")
            await session.push_text("世界！")
            await session.end_input()
            async for frame in session:
                play(frame.data)
    """

    def __init__(
        self,
        gateway: UnifiedTTSGateway,
        config: TTSRequestConfig,
        provider_chain: list[BaseTTSProvider],
    ) -> None:
        self._gateway = gateway
        self._config = config
        self._provider_chain = provider_chain
        self._text_queue: asyncio.Queue[tuple[str, list[dict[str, str]]] | object] = asyncio.Queue(
            maxsize=max(0, gateway.config.text_queue_maxsize)
        )
        self._frame_queue: asyncio.Queue[AudioFrame | Exception | object] = asyncio.Queue(
            maxsize=max(0, gateway.config.frame_queue_maxsize)
        )
        self._cancel_event = asyncio.Event()
        self._ended = False
        self._started = False
        self._worker_task: asyncio.Task[None] | None = None
        self._active_bidi_session: BidirectionalSession | None = None
        self.metrics = SessionMetrics()
        self._start_time = time.perf_counter()
        self._sanitizer = StreamingTextSanitizer() if config.sanitize_text else None
        self._aligner = (
            PCMFrameAligner(config.audio_format, config.frame_duration_ms)
            if (config.frame_duration_ms and config.audio_format.is_raw_pcm)
            else None
        )
        self._pacer = RealtimePacer() if config.enable_pacing else None
        self._cumulative_audio_ms = 0.0
        self._segment_start_ms: dict[int, float] = {}
        self._emit_seq = 0
        self._last_emitted_meta: tuple[str, ProviderMode, int] = ("", ProviderMode.BATCH, 0)
        self._segment_actions: dict[int, list[dict[str, str]]] = {}

    async def __aenter__(self) -> UnifiedTTSSession:
        self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._start_time = time.perf_counter()
            self._worker_task = asyncio.create_task(self._run_with_fallback())

    async def push_text(self, delta: str) -> None:
        """Push an incremental text chunk into the duplex stream (applies backpressure & optional sanitizer)."""
        if not self._started:
            self.start()
        if self._ended or self._cancel_event.is_set():
            return
        if not delta:
            return
        actions: list[dict[str, str]] = []
        if self._sanitizer is not None:
            delta = self._sanitizer.push(delta)
            actions = self._sanitizer.pop_actions()
            if not delta and not actions:
                return
        await self._text_queue.put((delta, actions))

    async def end_input(self) -> None:
        """Signal end of incremental text input."""
        if not self._started:
            self.start()
        if not self._ended:
            if self._sanitizer is not None:
                tail = self._sanitizer.flush()
                actions = self._sanitizer.pop_actions()
                if tail or actions:
                    await self._text_queue.put((tail, actions))
            self._ended = True
            await self._text_queue.put(_EOF)

    async def cancel(self) -> None:
        """Cancel synthesis immediately (supports barge-in / user interruption)."""
        if self._cancel_event.is_set():
            return
        self._cancel_event.set()
        self.metrics.cancelled = True
        if self._active_bidi_session is not None:
            try:
                await self._active_bidi_session.cancel()
            except Exception:
                logger.debug("Ignoring error during active bidi session cancel", exc_info=True)
        if not self._ended:
            self._ended = True
            _force_put_sentinel(self._text_queue, _EOF)
        # Unblock any consumer waiting on frame_queue
        _force_put_sentinel(self._frame_queue, _EOF)

    async def close(self) -> None:
        if not self._ended:
            if self._cancel_event.is_set():
                self._ended = True
                _force_put_sentinel(self._text_queue, _EOF)
            else:
                await self.end_input()
        if self._worker_task is not None and not self._worker_task.done():
            if self._cancel_event.is_set():
                self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self.metrics.total_duration_ms = (time.perf_counter() - self._start_time) * 1000.0

    def __aiter__(self) -> AsyncIterator[AudioFrame]:
        return self._iterate_frames()

    async def _iterate_frames(self) -> AsyncIterator[AudioFrame]:
        if not self._started:
            self.start()
        while True:
            item = await self._frame_queue.get()
            if item is _EOF:
                break
            if isinstance(item, Exception):
                raise item
            assert isinstance(item, AudioFrame)
            yield item

    async def _push_finalized_frame(self, frame: AudioFrame, duration_ms: float) -> None:
        if self._cancel_event.is_set():
            return
        seg_actions = self._segment_actions.pop(frame.segment_index, None)
        if seg_actions:
            frame.metadata["actions"] = seg_actions
        if self._pacer is not None and duration_ms > 0:
            await self._pacer.pace(duration_ms, self._cancel_event)
            if self._cancel_event.is_set():
                return
        now_ms = (time.perf_counter() - self._start_time) * 1000.0
        if self.metrics.ttfa_ms is None:
            self.metrics.ttfa_ms = now_ms
        frame.latency_ms = now_ms
        self.metrics.total_frames += 1
        self.metrics.total_bytes += len(frame.data)
        await self._frame_queue.put(frame)

    async def _emit_frame(self, frame: AudioFrame) -> None:
        if self._cancel_event.is_set():
            return
        seg_idx = frame.segment_index
        if seg_idx not in self._segment_start_ms:
            self._segment_start_ms[seg_idx] = self._cumulative_audio_ms
        seg_offset = self._segment_start_ms[seg_idx]

        # Shift relative per-segment word timestamps onto the global monotonic timeline
        shifted_ts: list[WordTimestamp] = []
        if frame.timestamps:
            if seg_idx > 0 and seg_offset > 0.0:
                shifted_ts = [
                    WordTimestamp(
                        word=t.word,
                        start_ms=round(t.start_ms + seg_offset, 2),
                        end_ms=round(t.end_ms + seg_offset, 2),
                        segment_index=seg_idx,
                        char_offset=t.char_offset,
                    )
                    for t in frame.timestamps
                ]
            else:
                shifted_ts = list(frame.timestamps)

        self._last_emitted_meta = (frame.provider, frame.mode, seg_idx)

        # Path A: Fixed-duration PCM frame alignment (e.g., strict 20ms frames)
        if self._aligner is not None and frame.data:
            aligned = self._aligner.push(frame.data)
            if not aligned and shifted_ts:
                # Emit timestamp/viseme-only frame if buffer hasn't filled a 20ms window yet
                vis = (
                    timestamps_to_visemes(shifted_ts, segment_index=seg_idx)
                    if self._config.enable_visemes
                    else []
                )
                meta_frame = AudioFrame(
                    data=b"",
                    audio_format=frame.audio_format,
                    sequence=self._emit_seq,
                    segment_index=seg_idx,
                    timestamps=shifted_ts,
                    visemes=vis,
                    audio_offset_ms=self._aligner.emitted_ms,
                    provider=frame.provider,
                    mode=frame.mode,
                    metadata=dict(frame.metadata),
                )
                self._emit_seq += 1
                await self._push_finalized_frame(meta_frame, 0.0)
                return

            first = True
            for chunk_bytes, start_ms in aligned:
                ts_here = shifted_ts if first else []
                vis_here = []
                if self._config.enable_visemes:
                    if ts_here:
                        vis_here = timestamps_to_visemes(ts_here, segment_index=seg_idx)
                    else:
                        ac = acoustic_viseme_from_pcm(
                            chunk_bytes, frame.audio_format, start_ms=start_ms, segment_index=seg_idx
                        )
                        if ac is not None:
                            vis_here = [ac]
                out_frame = AudioFrame(
                    data=chunk_bytes,
                    audio_format=frame.audio_format,
                    sequence=self._emit_seq,
                    segment_index=seg_idx,
                    is_final=False,
                    timestamps=ts_here,
                    visemes=vis_here,
                    audio_offset_ms=start_ms,
                    provider=frame.provider,
                    mode=frame.mode,
                    metadata=dict(frame.metadata),
                )
                self._emit_seq += 1
                self._cumulative_audio_ms = start_ms + self._aligner.frame_duration_ms
                first = False
                await self._push_finalized_frame(out_frame, float(self._aligner.frame_duration_ms))
            return

        # Path B: Pass-through framing with global audio_offset_ms & optional Lip-Sync visemes
        frame.timestamps = shifted_ts
        frame.audio_offset_ms = round(self._cumulative_audio_ms, 2)
        dur_ms = 0.0
        if frame.data and frame.audio_format.is_raw_pcm:
            samples = len(frame.data) / frame.audio_format.bytes_per_sample
            dur_ms = (samples / frame.audio_format.sample_rate) * 1000.0
            self._cumulative_audio_ms += dur_ms

        if self._config.enable_visemes and not frame.visemes:
            if shifted_ts:
                frame.visemes = timestamps_to_visemes(shifted_ts, segment_index=seg_idx)
            elif frame.data and frame.audio_format.is_raw_pcm:
                ac = acoustic_viseme_from_pcm(
                    frame.data, frame.audio_format, start_ms=frame.audio_offset_ms, segment_index=seg_idx
                )
                if ac is not None:
                    frame.visemes = [ac]

        await self._push_finalized_frame(frame, dur_ms)

    async def _flush_aligner(self) -> None:
        if self._aligner is None or self._cancel_event.is_set():
            return
        tail = self._aligner.flush(pad_silence=True)
        if tail is None:
            return
        chunk_bytes, start_ms = tail
        prov, mode, seg_idx = self._last_emitted_meta
        vis_here = []
        if self._config.enable_visemes:
            ac = acoustic_viseme_from_pcm(
                chunk_bytes, self._config.audio_format, start_ms=start_ms, segment_index=seg_idx
            )
            if ac is not None:
                vis_here = [ac]
        out_frame = AudioFrame(
            data=chunk_bytes,
            audio_format=self._config.audio_format,
            sequence=self._emit_seq,
            segment_index=seg_idx,
            is_final=True,
            visemes=vis_here,
            audio_offset_ms=start_ms,
            provider=prov,
            mode=mode,
        )
        self._emit_seq += 1
        self._cumulative_audio_ms = start_ms + self._aligner.frame_duration_ms
        await self._push_finalized_frame(out_frame, float(self._aligner.frame_duration_ms))

    async def _run_with_fallback(self) -> None:
        """Execute providers in priority order; seamlessly degrade on recoverable failure."""
        buffered_deltas: list[tuple[str, list[dict[str, str]]]] = []
        input_closed = False

        async def next_delta_for_attempt(replay_idx: list[int]) -> tuple[str, list[dict[str, str]]] | object:
            nonlocal input_closed
            if replay_idx[0] < len(buffered_deltas):
                val = buffered_deltas[replay_idx[0]]
                replay_idx[0] += 1
                return val
            if input_closed:
                return _EOF
            item = await self._text_queue.get()
            if item is _EOF:
                input_closed = True
                return _EOF
            assert isinstance(item, tuple)
            buffered_deltas.append(item)
            replay_idx[0] += 1
            return item

        errors: list[str] = []
        sequence_counter = [0]
        resilience = self._gateway.resilience

        try:
            for idx, provider in enumerate(self._provider_chain):
                if self._cancel_event.is_set():
                    break
                replay_idx = [0]
                frames_before = self.metrics.total_frames

                # Circuit-breaker check if resilience policy is attached
                if resilience is not None and not resilience.allow_request(provider.name):
                    exc = ProviderExecutionError(f"Circuit breaker OPEN for provider '{provider.name}'")
                    errors.append(f"{provider.name}: {exc}")
                    has_next = idx + 1 < len(self._provider_chain)
                    self.metrics.fallback_history.append(
                        {
                            "from_provider": provider.name,
                            "from_mode": provider.mode.value,
                            "reason": str(exc),
                            "to_provider": self._provider_chain[idx + 1].name if has_next else "none",
                        }
                    )
                    if not has_next:
                        _force_put_sentinel(
                            self._frame_queue,
                            AllProvidersFailedError("All TTS providers failed: " + " | ".join(errors)),
                        )
                        return
                    continue

                try:
                    provider.validate_config(
                        self._config,
                        strict_timestamps=self._gateway.config.strict_word_timestamps,
                    )
                    self.metrics.provider_used = provider.name
                    self.metrics.mode_used = provider.mode

                    if provider.mode == ProviderMode.NATIVE_BIDIRECTIONAL:
                        await self._execute_native_bidirectional(
                            provider, next_delta_for_attempt, replay_idx, sequence_counter
                        )
                    elif provider.mode == ProviderMode.SEGMENTED_STREAMING:
                        await self._execute_segmented_streaming(
                            provider, next_delta_for_attempt, replay_idx, sequence_counter
                        )
                    else:
                        await self._execute_batch(
                            provider, next_delta_for_attempt, replay_idx, sequence_counter
                        )
                    await self._flush_aligner()
                    if resilience is not None:
                        resilience.record_success(provider.name)
                    return
                except _FAILOVER_EXCEPTIONS as exc:
                    if self._cancel_event.is_set():
                        return
                    if resilience is not None and not isinstance(exc, UnsupportedCapabilityError):
                        resilience.record_failure(provider.name)
                    errors.append(f"{provider.name}: {exc}")
                    has_next = idx + 1 < len(self._provider_chain)
                    emitted_already = self.metrics.total_frames > frames_before
                    self.metrics.fallback_history.append(
                        {
                            "from_provider": provider.name,
                            "from_mode": provider.mode.value,
                            "reason": str(exc),
                            "to_provider": (
                                self._provider_chain[idx + 1].name
                                if (has_next and (not emitted_already or self._gateway.config.allow_midstream_fallback))
                                else "none"
                            ),
                        }
                    )
                    if not has_next or (emitted_already and not self._gateway.config.allow_midstream_fallback):
                        _force_put_sentinel(
                            self._frame_queue,
                            AllProvidersFailedError(
                                "All TTS providers failed: " + " | ".join(errors)
                            ),
                        )
                        return
                    # If frames were already emitted before failure, only continue remaining deltas
                    if emitted_already:
                        logger.warning(
                            "Mid-stream failover from %s to %s after %d frames",
                            provider.name,
                            self._provider_chain[idx + 1].name,
                            self.metrics.total_frames - frames_before,
                        )
                        buffered_deltas.clear()
                except Exception as exc:
                    # Non-recoverable programming bug: surface directly without silent failover
                    if not self._cancel_event.is_set():
                        _force_put_sentinel(self._frame_queue, exc)
                    return
        finally:
            self.metrics.total_duration_ms = (time.perf_counter() - self._start_time) * 1000.0
            if self._gateway.metrics_observer is not None:
                self._gateway.metrics_observer.record_session(self.metrics)
            _force_put_sentinel(self._frame_queue, _EOF)

    async def _execute_native_bidirectional(
        self,
        provider: BaseTTSProvider,
        get_next_delta,
        replay_idx: list[int],
        seq: list[int],
    ) -> None:
        # Wait for the first non-empty text delta before opening an upstream WS session.
        # Avoids upstream InvalidParameter errors (e.g. DashScope) on empty/think-only turns.
        first_text: str | None = None
        while not self._cancel_event.is_set():
            item = await get_next_delta(replay_idx)
            if item is _EOF:
                return
            assert isinstance(item, tuple)
            text_delta, delta_actions = item
            if delta_actions:
                self._segment_actions.setdefault(0, []).extend(delta_actions)
            if text_delta and text_delta.strip():
                first_text = text_delta
                break

        if first_text is None or self._cancel_event.is_set():
            return

        session = await asyncio.wait_for(
            provider.open_bidirectional_session(self._config),
            timeout=self._gateway.config.segment_timeout_s,
        )
        self._active_bidi_session = session

        async def sender() -> None:
            await session.send_text(first_text)
            while not self._cancel_event.is_set():
                item = await get_next_delta(replay_idx)
                if item is _EOF:
                    await session.end_input()
                    break
                assert isinstance(item, tuple)
                text_delta, delta_actions = item
                if delta_actions:
                    self._segment_actions.setdefault(0, []).extend(delta_actions)
                if text_delta:
                    await session.send_text(text_delta)

        async def receiver() -> None:
            async for frame in session.receive_frames():
                if self._cancel_event.is_set():
                    break
                frame.sequence = seq[0]
                seq[0] += 1
                frame.provider = provider.name
                frame.mode = ProviderMode.NATIVE_BIDIRECTIONAL
                await self._emit_frame(frame)

        send_task = asyncio.create_task(sender())
        recv_task = asyncio.create_task(receiver())
        try:
            done, pending = await asyncio.wait(
                {send_task, recv_task}, return_when=asyncio.FIRST_EXCEPTION
            )
            for task in done:
                exc = task.exception()
                if exc is not None:
                    for p in pending:
                        p.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    raise exc
            if pending:
                await asyncio.gather(*pending)
            self.metrics.segments_processed = max(self.metrics.segments_processed, 1)
        finally:
            for t in (send_task, recv_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(send_task, recv_task, return_exceptions=True)
            self._active_bidi_session = None
            await session.close()

    async def _execute_segmented_streaming(
        self,
        provider: BaseTTSProvider,
        get_next_delta,
        replay_idx: list[int],
        seq: list[int],
    ) -> None:
        segmenter = StreamingTextSegmenter(
            max_text_length=provider.capabilities.max_text_length,
            config=self._gateway.config.segmenter,
        )
        prefetch_limit = max(1, self._gateway.config.max_prefetch_segments)
        in_flight_queues: asyncio.Queue[
            tuple[int, asyncio.Queue[AudioFrame | Exception | object]] | object
        ] = asyncio.Queue(maxsize=prefetch_limit)
        producer_error: list[Exception] = []
        segment_tasks: set[asyncio.Task[None]] = set()
        seg_timeout = self._gateway.config.segment_timeout_s

        async def run_segment(seg_idx: int, seg_text: str, out_q: asyncio.Queue) -> None:
            try:
                async def _drain() -> None:
                    async for frame in provider.synthesize_stream(
                        seg_text, self._config, self._cancel_event
                    ):
                        if self._cancel_event.is_set():
                            break
                        frame.segment_index = seg_idx
                        frame.provider = provider.name
                        frame.mode = ProviderMode.SEGMENTED_STREAMING
                        await out_q.put(frame)

                await asyncio.wait_for(_drain(), timeout=seg_timeout)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _force_put_sentinel(out_q, exc)
            finally:
                _force_put_sentinel(out_q, _EOF)

        def spawn_segment(seg_idx: int, seg_text: str) -> asyncio.Queue:
            q: asyncio.Queue = asyncio.Queue(maxsize=max(8, self._gateway.config.frame_queue_maxsize))
            task = asyncio.create_task(run_segment(seg_idx, seg_text, q))
            segment_tasks.add(task)
            task.add_done_callback(segment_tasks.discard)
            return q

        async def producer() -> None:
            seg_idx = 0
            pending_seg_actions: list[dict[str, str]] = []
            try:
                while not self._cancel_event.is_set():
                    item = await get_next_delta(replay_idx)
                    if item is _EOF:
                        for seg in segmenter.flush():
                            if self._cancel_event.is_set():
                                break
                            if pending_seg_actions:
                                self._segment_actions[seg_idx] = list(pending_seg_actions)
                                pending_seg_actions.clear()
                            q = spawn_segment(seg_idx, seg)
                            await in_flight_queues.put((seg_idx, q))
                            seg_idx += 1
                        break
                    assert isinstance(item, tuple)
                    text_delta, delta_actions = item
                    if delta_actions:
                        pending_seg_actions.extend(delta_actions)
                    if not text_delta:
                        continue
                    for seg in segmenter.push(text_delta):
                        if self._cancel_event.is_set():
                            break
                        if pending_seg_actions:
                            self._segment_actions[seg_idx] = list(pending_seg_actions)
                            pending_seg_actions.clear()
                        q = spawn_segment(seg_idx, seg)
                        await in_flight_queues.put((seg_idx, q))
                        seg_idx += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                producer_error.append(exc)
            finally:
                _force_put_sentinel(in_flight_queues, _EOF)

        prod_task = asyncio.create_task(producer())
        try:
            while True:
                entry = await in_flight_queues.get()
                if entry is _EOF:
                    break
                seg_idx, seg_q = entry  # type: ignore[misc]
                self.metrics.segments_processed += 1
                while True:
                    item = await seg_q.get()
                    if item is _EOF:
                        break
                    if isinstance(item, Exception):
                        raise item
                    if self._cancel_event.is_set():
                        break
                    assert isinstance(item, AudioFrame)
                    item.sequence = seq[0]
                    seq[0] += 1
                    item.is_final = False
                    await self._emit_frame(item)
                if self._cancel_event.is_set():
                    break
            await prod_task
            if producer_error:
                raise producer_error[0]
        finally:
            if not prod_task.done():
                prod_task.cancel()
            for task in list(segment_tasks):
                if not task.done():
                    task.cancel()
            await asyncio.gather(prod_task, *list(segment_tasks), return_exceptions=True)

    async def _execute_batch(
        self,
        provider: BaseTTSProvider,
        get_next_delta,
        replay_idx: list[int],
        seq: list[int],
    ) -> None:
        segmenter = StreamingTextSegmenter(
            max_text_length=provider.capabilities.max_text_length,
            config=self._gateway.config.segmenter,
        )
        frame_size = max(256, self._config.chunk_size_bytes or self._gateway.config.batch_frame_size_bytes)
        seg_timeout = self._gateway.config.segment_timeout_s

        async def process_segment(seg_idx: int, seg_text: str) -> None:
            if self._cancel_event.is_set():
                return
            full_frame = await asyncio.wait_for(
                provider.synthesize_batch(seg_text, self._config, self._cancel_event),
                timeout=seg_timeout,
            )
            if self._cancel_event.is_set():
                return
            self.metrics.segments_processed += 1
            raw = full_frame.data
            if not raw:
                return
            # Slice complete audio payload into continuous uniform streaming frames
            offset = 0
            total_len = len(raw)
            first_slice = True
            while offset < total_len and not self._cancel_event.is_set():
                chunk = raw[offset : offset + frame_size]
                offset += frame_size
                frame = AudioFrame(
                    data=chunk,
                    audio_format=full_frame.audio_format,
                    sequence=seq[0],
                    segment_index=seg_idx,
                    is_final=False,
                    timestamps=full_frame.timestamps if first_slice else [],
                    provider=provider.name,
                    mode=ProviderMode.BATCH,
                    metadata=dict(full_frame.metadata),
                )
                first_slice = False
                seq[0] += 1
                await self._emit_frame(frame)

        seg_idx = 0
        pending_seg_actions: list[dict[str, str]] = []
        while not self._cancel_event.is_set():
            item = await get_next_delta(replay_idx)
            if item is _EOF:
                for seg in segmenter.flush():
                    if pending_seg_actions:
                        self._segment_actions[seg_idx] = list(pending_seg_actions)
                        pending_seg_actions.clear()
                    await process_segment(seg_idx, seg)
                    seg_idx += 1
                break
            assert isinstance(item, tuple)
            text_delta, delta_actions = item
            if delta_actions:
                pending_seg_actions.extend(delta_actions)
            if not text_delta:
                continue
            for seg in segmenter.push(text_delta):
                if pending_seg_actions:
                    self._segment_actions[seg_idx] = list(pending_seg_actions)
                    pending_seg_actions.clear()
                await process_segment(seg_idx, seg)
                seg_idx += 1


class UnifiedTTSGateway:
    """Central TTS gateway exposing one duplex streaming interface over all 3 provider tiers."""

    def __init__(
        self,
        config: GatewayConfig | None = None,
        *,
        resilience: Any | None = None,
        metrics_observer: Any | None = None,
    ) -> None:
        self.config = config or GatewayConfig()
        self.resilience = resilience
        self.metrics_observer = metrics_observer
        self._providers: dict[str, BaseTTSProvider] = {}
        self._default_fallback_order: list[str] = []

    async def __aenter__(self) -> UnifiedTTSGateway:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close all registered providers and release pooled HTTP/WS resources."""
        await asyncio.gather(
            *(p.aclose() for p in self._providers.values()),
            return_exceptions=True,
        )

    def register(self, provider: BaseTTSProvider, default_fallback: bool = False) -> None:
        self._providers[provider.name] = provider
        if default_fallback and provider.name not in self._default_fallback_order:
            self._default_fallback_order.append(provider.name)

    def get_provider(self, name: str) -> BaseTTSProvider:
        if name not in self._providers:
            raise KeyError(f"Unknown TTS provider: '{name}'. Registered: {list(self._providers)}")
        return self._providers[name]

    def list_capabilities(self) -> dict[str, dict]:
        """Return declared capabilities and inferred execution mode for all registered providers."""
        return {name: p.capabilities.to_dict() for name, p in self._providers.items()}

    def select_providers_by_capability(
        self,
        *,
        audio_format=None,
        require_word_timestamps: bool = False,
        require_cancel: bool = False,
        preferred_modes: tuple[ProviderMode, ...] = (
            ProviderMode.NATIVE_BIDIRECTIONAL,
            ProviderMode.SEGMENTED_STREAMING,
            ProviderMode.BATCH,
        ),
    ) -> list[str]:
        """Auto-select and rank providers matching capability constraints (lowest latency first)."""
        mode_rank = {mode: idx for idx, mode in enumerate(preferred_modes)}
        matched: list[BaseTTSProvider] = []
        for p in self._providers.values():
            cap = p.capabilities
            if audio_format is not None and audio_format not in cap.supported_audio_formats:
                continue
            if require_word_timestamps and not cap.word_timestamps:
                continue
            if require_cancel and not cap.cancel:
                continue
            if p.mode in mode_rank:
                matched.append(p)
        matched.sort(key=lambda p: mode_rank[p.mode])
        return [p.name for p in matched]

    def create_session(
        self,
        config: TTSRequestConfig,
        provider: str,
        fallbacks: list[str] | None = None,
    ) -> UnifiedTTSSession:
        """Create an interactive duplex TTS session (push text deltas, iterate audio frames)."""
        chain_names = [provider]
        fb_list = fallbacks if fallbacks is not None else self._default_fallback_order
        for fb in fb_list:
            if fb not in chain_names:
                chain_names.append(fb)
        providers = [self.get_provider(name) for name in chain_names]
        return UnifiedTTSSession(self, config, providers)

    async def stream(
        self,
        text_stream: AsyncIterable[str],
        config: TTSRequestConfig,
        provider: str,
        fallbacks: list[str] | None = None,
    ) -> AsyncIterator[AudioFrame]:
        """High-level async generator: pipe an LLM token stream in, yield AudioFrames out."""
        async with self.create_session(config, provider=provider, fallbacks=fallbacks) as session:
            async def feeder() -> None:
                async for delta in text_stream:
                    await session.push_text(delta)
                await session.end_input()

            feed_task = asyncio.create_task(feeder())
            try:
                async for frame in session:
                    yield frame
            finally:
                if not feed_task.done():
                    feed_task.cancel()
                    try:
                        await feed_task
                    except asyncio.CancelledError:
                        pass
