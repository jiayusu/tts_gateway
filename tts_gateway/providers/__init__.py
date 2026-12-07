"""Mainstream TTS provider adapters across commercial APIs and containerized OSS workers."""

from .batch import GoogleCloudTTSBatchProvider, LocalBatchTTSProvider
from .bidirectional import (
    CartesiaSonicProvider,
    DashScopeCosyVoiceProvider,
    ElevenLabsBidirectionalProvider,
    VolcengineBidirectionalProvider,
)
from .oss_worker import OpenSourceWorkerProvider
from .segmented import (
    AzureSpeechTTSProvider,
    FishAudioProvider,
    MiniMaxStreamingProvider,
    OpenAITTSProvider,
)

__all__ = [
    "ElevenLabsBidirectionalProvider",
    "CartesiaSonicProvider",
    "VolcengineBidirectionalProvider",
    "DashScopeCosyVoiceProvider",
    "OpenAITTSProvider",
    "AzureSpeechTTSProvider",
    "MiniMaxStreamingProvider",
    "FishAudioProvider",
    "GoogleCloudTTSBatchProvider",
    "LocalBatchTTSProvider",
    "OpenSourceWorkerProvider",
]
