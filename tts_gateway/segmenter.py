"""Streaming multilingual text segmenter for segmented-streaming and batch providers."""

from __future__ import annotations

import re
from dataclasses import dataclass

STRONG_PUNCTUATION = set("。！？!?;\n；")
SOFT_PUNCTUATION = set("，,、：:")
# Common English abbreviations that should not trigger sentence split on "."
ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "e.g.", "i.e.", "vs.", "etc.")


@dataclass
class SegmenterConfig:
    """Tuning parameters for low-latency gateway sentence segmentation."""

    first_chunk_min_chars: int = 8
    min_chars: int = 16
    soft_max_chars: int = 80
    hard_max_chars: int = 200


class StreamingTextSegmenter:
    """Incrementally splits token-by-token text into speakable segments.

    Design goals:
      1. Ultra-low TTFA: allows early flush on soft punctuation for the very first chunk.
      2. Multilingual accuracy: handles CJK & Latin punctuation, avoids splitting decimals
         (e.g., 3.14) or common abbreviations (e.g., Dr., e.g.).
      3. Strict length safety: guarantees every emitted segment <= effective_max_length
         derived from the provider's `capabilities.max_text_length`.
    """

    def __init__(
        self,
        max_text_length: int,
        config: SegmenterConfig | None = None,
    ) -> None:
        if max_text_length <= 0:
            raise ValueError("max_text_length must be positive")
        self._config = config or SegmenterConfig()
        self._max_length = min(self._config.hard_max_chars, max_text_length)
        self._soft_max = min(self._config.soft_max_chars, self._max_length)
        self._buffer = ""
        self._emitted_count = 0

    @property
    def max_length(self) -> int:
        return self._max_length

    def push(self, delta: str) -> list[str]:
        """Feed an incremental text delta and return any complete segments ready to synthesize."""
        if not delta:
            return []
        self._buffer += delta
        return self._extract_ready_segments(force=False)

    def flush(self) -> list[str]:
        """Flush remaining buffered text at end-of-stream."""
        return self._extract_ready_segments(force=True)

    def reset(self) -> None:
        self._buffer = ""
        self._emitted_count = 0

    def _extract_ready_segments(self, force: bool) -> list[str]:
        segments: list[str] = []

        while self._buffer:
            # 1. Try splitting at a strong boundary (sentence end)
            split_idx = self._find_strong_split(self._buffer)
            if split_idx is not None:
                chunk = self._buffer[:split_idx].strip()
                self._buffer = self._buffer[split_idx:].lstrip()
                if chunk:
                    segments.extend(self._enforce_max_length(chunk))
                    self._emitted_count += 1
                continue

            # 2. First-chunk low-latency clause split or soft-max clause split
            min_threshold = (
                self._config.first_chunk_min_chars
                if self._emitted_count == 0
                else self._soft_max
            )
            if len(self._buffer) >= min_threshold:
                soft_idx = self._find_soft_split(self._buffer, min_threshold)
                if soft_idx is not None:
                    chunk = self._buffer[:soft_idx].strip()
                    self._buffer = self._buffer[soft_idx:].lstrip()
                    if chunk:
                        segments.extend(self._enforce_max_length(chunk))
                        self._emitted_count += 1
                    continue

            # 3. Hard max-length safeguard
            if len(self._buffer) >= self._max_length:
                cut = self._find_safe_hard_cut(self._buffer, self._max_length)
                chunk = self._buffer[:cut].strip()
                self._buffer = self._buffer[cut:].lstrip()
                if chunk:
                    segments.append(chunk)
                    self._emitted_count += 1
                continue

            # 4. End-of-stream flush
            if force:
                chunk = self._buffer.strip()
                self._buffer = ""
                if chunk:
                    segments.extend(self._enforce_max_length(chunk))
                    self._emitted_count += 1
            break

        return segments

    def _find_strong_split(self, text: str) -> int | None:
        min_chars = (
            self._config.first_chunk_min_chars
            if self._emitted_count == 0
            else self._config.min_chars
        )
        for i, ch in enumerate(text):
            if ch in STRONG_PUNCTUATION:
                if i + 1 < min_chars and ch != "\n":
                    continue
                return i + 1
            if ch == ".":
                if self._is_valid_period_boundary(text, i) and i + 1 >= min_chars:
                    return i + 1
        return None

    def _find_soft_split(self, text: str, min_threshold: int) -> int | None:
        search_limit = min(len(text), self._max_length)
        for i in range(min_threshold - 1, search_limit):
            if text[i] in SOFT_PUNCTUATION:
                return i + 1
        return None

    @staticmethod
    def _is_valid_period_boundary(text: str, idx: int) -> bool:
        # Avoid splitting decimals like 3.14 or version numbers like v2.0
        prev_ch = text[idx - 1] if idx > 0 else ""
        next_ch = text[idx + 1] if idx + 1 < len(text) else ""
        if prev_ch.isdigit() and (next_ch.isdigit() or next_ch == ""):
            return False
        # Wait for lookahead if period is at the very end of current buffer and preceded by digit
        if next_ch == "" and prev_ch.isdigit():
            return False
        # Avoid splitting ellipsis "..."
        if next_ch == "." or prev_ch == ".":
            return False
        # Avoid common abbreviations
        prefix = text[: idx + 1]
        for abbr in ABBREVIATIONS:
            if prefix.endswith(abbr):
                return False
        # Require whitespace, CJK, or end-of-buffer after English period
        if next_ch and not (next_ch.isspace() or ord(next_ch) > 127):
            return False
        return True

    @staticmethod
    def _find_safe_hard_cut(text: str, limit: int) -> int:
        if len(text) <= limit:
            return len(text)
        # Prefer cutting on whitespace if within last 25% of limit (avoids cutting English words)
        window_start = max(1, int(limit * 0.75))
        for i in range(limit, window_start - 1, -1):
            if text[i - 1].isspace():
                return i
        return limit

    def _enforce_max_length(self, chunk: str) -> list[str]:
        if len(chunk) <= self._max_length:
            return [chunk]
        parts: list[str] = []
        remaining = chunk
        while len(remaining) > self._max_length:
            cut = self._find_safe_hard_cut(remaining, self._max_length)
            piece = remaining[:cut].strip()
            if piece:
                parts.append(piece)
            remaining = remaining[cut:].lstrip()
        if remaining:
            parts.append(remaining)
        return parts
