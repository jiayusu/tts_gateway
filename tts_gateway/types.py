"""Core data models, audio formats, and provider capability declarations."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AudioFormat(str, Enum):
    """Canonical audio output formats supported across TTS providers."""

    PCM_16KHZ_16BIT = "pcm_16000_s16le"
    PCM_24KHZ_16BIT = "pcm_24000_s16le"
    PCM_44KHZ_16BIT = "pcm_44100_s16le"
    MP3_128KBPS = "mp3_128kbps"
    MP3_24KHZ = "mp3_24000"
    OPUS_24KHZ = "opus_24000"
    OGG_OPUS = "ogg_opus"
    WAV_24KHZ = "wav_24000"
    MULAW_8KHZ = "mulaw_8000"

    @property
    def sample_rate(self) -> int:
        mapping = {
            AudioFormat.PCM_16KHZ_16BIT: 16000,
            AudioFormat.PCM_24KHZ_16BIT: 24000,
            AudioFormat.PCM_44KHZ_16BIT: 44100,
            AudioFormat.MP3_128KBPS: 44100,
            AudioFormat.MP3_24KHZ: 24000,
            AudioFormat.OPUS_24KHZ: 24000,
            AudioFormat.OGG_OPUS: 24000,
            AudioFormat.WAV_24KHZ: 24000,
            AudioFormat.MULAW_8KHZ: 8000,
        }
        return mapping[self]

    @property
    def is_raw_pcm(self) -> bool:
        return self in {
            AudioFormat.PCM_16KHZ_16BIT,
            AudioFormat.PCM_24KHZ_16BIT,
            AudioFormat.PCM_44KHZ_16BIT,
            AudioFormat.MULAW_8KHZ,
        }

    @property
    def bytes_per_sample(self) -> int:
        if self == AudioFormat.MULAW_8KHZ:
            return 1
        return 2

    def frame_size_bytes(self, duration_ms: int = 20) -> int:
        """Exact byte size for a fixed-duration mono frame (raw PCM / mu-law)."""
        return int(self.sample_rate * duration_ms // 1000) * self.bytes_per_sample

    @property
    def silence_byte(self) -> bytes:
        return b"\xff" if self == AudioFormat.MULAW_8KHZ else b"\x00"


class ProviderMode(str, Enum):
    """Execution tier derived from provider capabilities."""

    NATIVE_BIDIRECTIONAL = "native_bidirectional"
    SEGMENTED_STREAMING = "segmented_streaming"
    BATCH = "batch"


@dataclass(frozen=True)
class ProviderCapabilities:
    """Declarative capability contract required from every TTS provider adapter.

    All 6 required fields:
      - streaming_text_input: accepts incremental text deltas natively
      - streaming_audio_output: streams audio chunks progressively
      - cancel: supports active in-flight cancellation
      - word_timestamps: emits word/character-level alignment timestamps
      - supported_audio_formats: supported output AudioFormat tuple
      - max_text_length: max characters per request or segment
    """

    streaming_text_input: bool
    streaming_audio_output: bool
    cancel: bool
    word_timestamps: bool
    supported_audio_formats: tuple[AudioFormat, ...]
    max_text_length: int

    def __post_init__(self) -> None:
        if self.max_text_length <= 0:
            raise ValueError("max_text_length must be positive")
        if not self.supported_audio_formats:
            raise ValueError("supported_audio_formats must be non-empty")

    @property
    def mode(self) -> ProviderMode:
        if self.streaming_text_input and self.streaming_audio_output:
            return ProviderMode.NATIVE_BIDIRECTIONAL
        if self.streaming_audio_output:
            return ProviderMode.SEGMENTED_STREAMING
        return ProviderMode.BATCH

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "streaming_text_input": self.streaming_text_input,
            "streaming_audio_output": self.streaming_audio_output,
            "cancel": self.cancel,
            "word_timestamps": self.word_timestamps,
            "supported_audio_formats": [f.value for f in self.supported_audio_formats],
            "max_text_length": self.max_text_length,
        }


@dataclass(frozen=True)
class WordTimestamp:
    """Word or character timing alignment emitted alongside audio frames."""

    word: str
    start_ms: float
    end_ms: float
    segment_index: int = 0
    char_offset: int | None = None


@dataclass(frozen=True)
class VisemeEvent:
    """Standardized Lip-Sync viseme event (Oculus/ARKit-compatible 15-viseme set)."""

    viseme: str  # sil, PP, FF, TH, DD, kk, CH, SS, nn, RR, aa, E, ih, oh, ou
    start_ms: float
    end_ms: float
    weight: float = 1.0
    segment_index: int = 0


@dataclass
class TTSRequestConfig:
    """Unified synthesis request configuration."""

    voice: str = "default"
    model: str | None = None
    audio_format: AudioFormat = AudioFormat.PCM_24KHZ_16BIT
    speed: float = 1.0
    pitch: float = 0.0
    volume: float = 1.0
    language: str = "zh-CN"
    emotion: str | None = None
    enable_word_timestamps: bool = False
    enable_visemes: bool = False
    sanitize_text: bool = False
    frame_duration_ms: int | None = None  # e.g. 20 for strict 20ms PCM/mulaw framing
    enable_pacing: bool = False  # real-time 1.0x playback clock pacing
    chunk_size_bytes: int = 4096
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioFrame:
    """Unified audio frame emitted continuously by the gateway."""

    data: bytes
    audio_format: AudioFormat
    sequence: int
    segment_index: int = 0
    is_final: bool = False
    timestamps: list[WordTimestamp] = field(default_factory=list)
    visemes: list[VisemeEvent] = field(default_factory=list)
    audio_offset_ms: float = 0.0
    provider: str = ""
    mode: ProviderMode = ProviderMode.BATCH
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionMetrics:
    """Observability metrics collected per unified streaming session."""

    provider_used: str = ""
    mode_used: ProviderMode | None = None
    ttfa_ms: float | None = None
    total_duration_ms: float = 0.0
    total_frames: int = 0
    total_bytes: int = 0
    segments_processed: int = 0
    cancelled: bool = False
    fallback_history: list[dict[str, str]] = field(default_factory=list)


class TTSGatewayError(Exception):
    """Base exception for the TTS gateway."""


class UnsupportedCapabilityError(TTSGatewayError):
    """Raised when a request violates provider capability declarations."""


class ProviderExecutionError(TTSGatewayError):
    """Raised when an upstream TTS provider fails during synthesis."""


class AllProvidersFailedError(TTSGatewayError):
    """Raised when primary and all fallback providers fail."""
