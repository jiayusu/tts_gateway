"""Unified Duplex Streaming TTS Gateway Framework (v2)."""

from .base import BaseTTSProvider, BidirectionalSession
from .catalog import ProviderCatalog, ProviderCatalogEntry
from .gateway import GatewayConfig, UnifiedTTSGateway, UnifiedTTSSession
from .segmenter import SegmenterConfig, StreamingTextSegmenter
from .server import OpenAICompatibleTTSServer
from .transcoder import AudioTranscoder
from .types import (
    AllProvidersFailedError,
    AudioFormat,
    AudioFrame,
    ProviderCapabilities,
    ProviderExecutionError,
    ProviderMode,
    SessionMetrics,
    TTSGatewayError,
    TTSRequestConfig,
    UnsupportedCapabilityError,
    WordTimestamp,
)

__all__ = [
    "AudioFormat",
    "AudioFrame",
    "AudioTranscoder",
    "AllProvidersFailedError",
    "BaseTTSProvider",
    "BidirectionalSession",
    "GatewayConfig",
    "OpenAICompatibleTTSServer",
    "ProviderCapabilities",
    "ProviderCatalog",
    "ProviderCatalogEntry",
    "ProviderExecutionError",
    "ProviderMode",
    "SegmenterConfig",
    "SessionMetrics",
    "StreamingTextSegmenter",
    "TTSGatewayError",
    "TTSRequestConfig",
    "UnifiedTTSGateway",
    "UnifiedTTSSession",
    "UnsupportedCapabilityError",
    "WordTimestamp",
]
