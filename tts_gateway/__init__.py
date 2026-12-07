"""Unified Duplex Streaming TTS Gateway Framework (v3)."""

from .adapters import (
    AdapterFactory,
    HuggingFacePipelineAdapter,
    OpenAICompatAdapter,
    SherpaOnnxAdapter,
)
from .base import BaseTTSProvider, BidirectionalSession
from .catalog import (
    CatalogRegistry,
    ModelRecord,
    ProviderCatalog,
    ProviderCatalogEntry,
    ProviderRecord,
)
from .gateway import GatewayConfig, UnifiedTTSGateway, UnifiedTTSSession
from .observability import PrometheusMetricsObserver
from .resilience import CircuitBreakerPolicy
from .segmenter import SegmenterConfig, StreamingTextSegmenter
from .server import OpenAICompatibleTTSServer, create_tts_app
from .transcoder import AudioTranscoder, build_wav_header, strip_wav_header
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
    "AdapterFactory",
    "AllProvidersFailedError",
    "AudioFormat",
    "AudioFrame",
    "AudioTranscoder",
    "BaseTTSProvider",
    "BidirectionalSession",
    "CatalogRegistry",
    "CircuitBreakerPolicy",
    "GatewayConfig",
    "HuggingFacePipelineAdapter",
    "ModelRecord",
    "OpenAICompatAdapter",
    "OpenAICompatibleTTSServer",
    "PrometheusMetricsObserver",
    "ProviderCapabilities",
    "ProviderCatalog",
    "ProviderCatalogEntry",
    "ProviderExecutionError",
    "ProviderMode",
    "ProviderRecord",
    "SegmenterConfig",
    "SessionMetrics",
    "SherpaOnnxAdapter",
    "StreamingTextSegmenter",
    "TTSGatewayError",
    "TTSRequestConfig",
    "UnifiedTTSGateway",
    "UnifiedTTSSession",
    "UnsupportedCapabilityError",
    "WordTimestamp",
    "build_wav_header",
    "create_tts_app",
    "strip_wav_header",
]
