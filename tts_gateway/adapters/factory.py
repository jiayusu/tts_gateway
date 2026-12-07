"""AdapterFactory: instantiates the right reusable adapter family from CatalogRegistry."""

from __future__ import annotations

from typing import Any

from ..base import BaseTTSProvider
from ..catalog.registry import CatalogRegistry
from ..providers import (
    AzureSpeechTTSProvider,
    CartesiaSonicProvider,
    DashScopeCosyVoiceProvider,
    ElevenLabsBidirectionalProvider,
    FishAudioProvider,
    GoogleCloudTTSBatchProvider,
    MiniMaxStreamingProvider,
    OpenSourceWorkerProvider,
    VolcengineBidirectionalProvider,
)
from .openai_compat import OpenAICompatAdapter
from .runtime_adapters import HuggingFacePipelineAdapter, SherpaOnnxAdapter


class AdapterFactory:
    """Config-driven factory decoupling 200+ catalog models from bespoke adapter code."""

    def __init__(self, registry: CatalogRegistry) -> None:
        self._registry = registry

    def create_for_model(
        self,
        model_id: str,
        *,
        api_key: str = "",
        base_url_override: str | None = None,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> BaseTTSProvider:
        kw = dict(extra_kwargs or {})
        model = self._registry.get_model(model_id)
        provider = self._registry.get_provider(model.provider_id)
        family = model.adapter_family

        if family == "openai_compat":
            return OpenAICompatAdapter.from_catalog(
                provider, model, api_key=api_key, base_url_override=base_url_override, **kw
            )
        if family == "sherpa_onnx":
            return SherpaOnnxAdapter.from_catalog(model, **kw)
        if family == "hf_pipeline":
            return HuggingFacePipelineAdapter.from_catalog(model, **kw)
        if family == "oss_docker_worker":
            return OpenSourceWorkerProvider(
                name=model.model_id,
                worker_url=base_url_override or provider.base_url,
                capabilities=model.capabilities,
                **kw,
            )
        if family == "elevenlabs_ws":
            return ElevenLabsBidirectionalProvider(api_key=api_key, **kw)
        if family == "cartesia_ws":
            return CartesiaSonicProvider(api_key=api_key, **kw)
        if family == "volcengine_ws":
            return VolcengineBidirectionalProvider(
                app_id=kw.pop("app_id", ""), access_token=api_key, **kw
            )
        if family == "dashscope_ws":
            return DashScopeCosyVoiceProvider(api_key=api_key, **kw)
        if family == "azure_ssml":
            return AzureSpeechTTSProvider(subscription_key=api_key, **kw)
        if family == "minimax_sse":
            return MiniMaxStreamingProvider(api_key=api_key, group_id=kw.pop("group_id", ""), **kw)
        if family == "fish_http":
            return FishAudioProvider(api_key=api_key, **kw)
        if family == "google_batch":
            return GoogleCloudTTSBatchProvider(api_key=api_key, **kw)

        raise NotImplementedError(
            f"Model '{model_id}' uses adapter_family '{family}' (status={model.integration_status}); "
            "bind a concrete adapter or switch to an openai_compat / oss_docker_worker endpoint."
        )
