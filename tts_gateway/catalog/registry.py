"""Two-Tier Catalog Registry (providers.json + models.json) with referential integrity & filtering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..types import AudioFormat, ProviderCapabilities, ProviderMode

_CATALOG_DIR = Path(__file__).parent
DEFAULT_PROVIDERS_PATH = _CATALOG_DIR / "providers.json"
DEFAULT_MODELS_PATH = _CATALOG_DIR / "models.json"

VALID_STATUSES = {"verified", "config_only", "community", "planned"}


@dataclass(frozen=True)
class ProviderRecord:
    id: str
    display_name: str
    category: str
    region: str
    adapter_family: str
    integration_status: str
    auth_type: str
    base_url: str


@dataclass(frozen=True)
class ModelRecord:
    model_id: str
    provider_id: str
    display_name: str
    architecture: str
    adapter_family: str
    integration_status: str
    capabilities: ProviderCapabilities
    voice_cloning: bool
    emotion_control: bool
    ssml: bool
    languages: tuple[str, ...]
    billing_unit: str
    source_repo: str | None = None

    @property
    def mode(self) -> ProviderMode:
        return self.capabilities.mode


class CatalogRegistry:
    """Queryable two-tier registry separating Vendors/Platforms from Schedulable Models."""

    def __init__(
        self,
        providers: list[ProviderRecord],
        models: list[ModelRecord],
        version: str = "2026.12-v3",
    ) -> None:
        self.version = version
        self._providers: dict[str, ProviderRecord] = {p.id: p for p in providers}
        self._models: dict[str, ModelRecord] = {m.model_id: m for m in models}

        # Verify referential integrity
        for m in models:
            if m.provider_id not in self._providers:
                raise ValueError(f"Model '{m.model_id}' references unknown provider_id '{m.provider_id}'")
            if m.integration_status not in VALID_STATUSES:
                raise ValueError(f"Model '{m.model_id}' has invalid integration_status '{m.integration_status}'")

    @classmethod
    def load(
        cls,
        providers_path: Path = DEFAULT_PROVIDERS_PATH,
        models_path: Path = DEFAULT_MODELS_PATH,
    ) -> CatalogRegistry:
        p_raw = json.loads(providers_path.read_text(encoding="utf-8"))
        m_raw = json.loads(models_path.read_text(encoding="utf-8"))

        providers = [
            ProviderRecord(
                id=p["id"],
                display_name=p["display_name"],
                category=p["category"],
                region=p["region"],
                adapter_family=p["adapter_family"],
                integration_status=p["integration_status"],
                auth_type=p["auth_type"],
                base_url=p.get("base_url", ""),
            )
            for p in p_raw["providers"]
        ]
        models: list[ModelRecord] = []
        for m in m_raw["models"]:
            c = m["capabilities"]
            cap = ProviderCapabilities(
                streaming_text_input=bool(c["streaming_text_input"]),
                streaming_audio_output=bool(c["streaming_audio_output"]),
                cancel=bool(c["cancel"]),
                word_timestamps=bool(c["word_timestamps"]),
                supported_audio_formats=tuple(AudioFormat(f) for f in c["supported_audio_formats"]),
                max_text_length=int(c["max_text_length"]),
            )
            f = m["features"]
            models.append(
                ModelRecord(
                    model_id=m["model_id"],
                    provider_id=m["provider_id"],
                    display_name=m["display_name"],
                    architecture=m.get("architecture", "proprietary"),
                    adapter_family=m["adapter_family"],
                    integration_status=m["integration_status"],
                    capabilities=cap,
                    voice_cloning=bool(f["voice_cloning"]),
                    emotion_control=bool(f["emotion_control"]),
                    ssml=bool(f["ssml"]),
                    languages=tuple(m["languages"]),
                    billing_unit=m["billing_unit"],
                    source_repo=m.get("source_repo"),
                )
            )
        return cls(providers=providers, models=models, version=m_raw.get("version", "2026.12-v3"))

    def get_provider(self, provider_id: str) -> ProviderRecord:
        return self._providers[provider_id]

    def get_model(self, model_id: str) -> ModelRecord:
        return self._models[model_id]

    def all_providers(self) -> list[ProviderRecord]:
        return list(self._providers.values())

    def all_models(self) -> list[ModelRecord]:
        return list(self._models.values())

    def query_models(
        self,
        *,
        provider_id: str | None = None,
        category: str | None = None,
        adapter_family: str | None = None,
        integration_status: str | None = None,
        mode: ProviderMode | None = None,
        language: str | None = None,
        require_voice_cloning: bool = False,
        require_emotion_control: bool = False,
    ) -> list[ModelRecord]:
        out: list[ModelRecord] = []
        for m in self._models.values():
            prov = self._providers[m.provider_id]
            if provider_id and m.provider_id != provider_id:
                continue
            if category and prov.category != category:
                continue
            if adapter_family and m.adapter_family != adapter_family:
                continue
            if integration_status and m.integration_status != integration_status:
                continue
            if mode and m.mode != mode:
                continue
            if language and language not in m.languages and not any(
                l.startswith("multilingual") for l in m.languages
            ):
                continue
            if require_voice_cloning and not m.voice_cloning:
                continue
            if require_emotion_control and not m.emotion_control:
                continue
            out.append(m)
        rank = {
            ProviderMode.NATIVE_BIDIRECTIONAL: 0,
            ProviderMode.SEGMENTED_STREAMING: 1,
            ProviderMode.BATCH: 2,
        }
        out.sort(key=lambda m: (rank[m.mode], m.model_id))
        return out

    def stats(self) -> dict[str, Any]:
        by_family: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for m in self._models.values():
            by_family[m.adapter_family] = by_family.get(m.adapter_family, 0) + 1
            by_status[m.integration_status] = by_status.get(m.integration_status, 0) + 1
        return {
            "providers": len(self._providers),
            "models": len(self._models),
            "models_by_adapter_family": by_family,
            "models_by_status": by_status,
        }
