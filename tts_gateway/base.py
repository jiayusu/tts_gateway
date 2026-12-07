"""Abstract Provider Adapter Layer enforcing capability declarations and unified hooks."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from .types import (
    AudioFrame,
    ProviderCapabilities,
    ProviderMode,
    TTSRequestConfig,
    UnsupportedCapabilityError,
)


class BidirectionalSession(ABC):
    """Active duplex session for native bidirectional streaming providers."""

    @abstractmethod
    async def send_text(self, delta: str) -> None:
        """Push an incremental text delta directly to the upstream provider."""

    @abstractmethod
    async def end_input(self) -> None:
        """Signal that no more text will arrive for this session."""

    @abstractmethod
    def receive_frames(self) -> AsyncIterator[AudioFrame]:
        """Yield audio frames continuously as they arrive from the upstream provider."""

    @abstractmethod
    async def cancel(self) -> None:
        """Actively cancel synthesis on the upstream provider."""

    @abstractmethod
    async def close(self) -> None:
        """Release network resources cleanly."""


class BaseTTSProvider(ABC):
    """Base adapter that every TTS vendor/model integration must implement."""

    name: str
    capabilities: ProviderCapabilities

    def validate_config(self, config: TTSRequestConfig, strict_timestamps: bool = False) -> None:
        """Validate request parameters against declared capabilities."""
        if config.audio_format not in self.capabilities.supported_audio_formats:
            supported = ", ".join(f.value for f in self.capabilities.supported_audio_formats)
            raise UnsupportedCapabilityError(
                f"Provider '{self.name}' does not support audio format "
                f"'{config.audio_format.value}'. Supported: [{supported}]"
            )
        if strict_timestamps and config.enable_word_timestamps and not self.capabilities.word_timestamps:
            raise UnsupportedCapabilityError(
                f"Provider '{self.name}' does not support word_timestamps."
            )

    @property
    def mode(self) -> ProviderMode:
        return self.capabilities.mode

    async def open_bidirectional_session(
        self, config: TTSRequestConfig
    ) -> BidirectionalSession:
        """Required when capabilities.mode == ProviderMode.NATIVE_BIDIRECTIONAL."""
        raise NotImplementedError(
            f"Provider '{self.name}' does not implement native bidirectional streaming."
        )

    async def synthesize_stream(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[AudioFrame]:
        """Required when capabilities.mode == ProviderMode.SEGMENTED_STREAMING."""
        raise NotImplementedError(
            f"Provider '{self.name}' does not implement segmented audio streaming."
        )
        yield  # pragma: no cover

    async def synthesize_batch(
        self,
        text: str,
        config: TTSRequestConfig,
        cancel_event: asyncio.Event,
    ) -> AudioFrame:
        """Required when capabilities.mode == ProviderMode.BATCH."""
        raise NotImplementedError(
            f"Provider '{self.name}' does not implement batch synthesis."
        )

    async def aclose(self) -> None:
        """Release any pooled network or runtime resources held by this provider."""
        return None
