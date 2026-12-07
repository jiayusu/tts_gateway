"""Capability Catalog loader, schema validator, and multi-dimensional router."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..types import AudioFormat, ProviderCapabilities, ProviderMode

_CATALOG_DIR = Path(__file__).parent
DEFAULT_CATALOG_PATH = _CATALOG_DIR / "providers_catalog.json"
DEFAULT_SCHEMA_PATH = _CATALOG_DIR / "provider_schema.json"

VALID_CATEGORIES = {
    "overseas_ai_native",
    "cn_llm_voice",
    "public_cloud",
    "llm_native_voice",
    "oss_zh_multilingual",
    "oss_en_international",
}
VALID_PROTOCOLS = {"websocket_duplex", "http_chunked", "http_sse", "http_batch", "grpc"}
VALID_DEPLOYMENTS = {"cloud_api", "docker_microservice"}


@dataclass(frozen=True)
class ProviderCatalogEntry:
    id: str
    display_name: str
    category: str
    protocol: str
    deployment: str
    models: tuple[str, ...]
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


class ProviderCatalog:
    """In-memory queryable catalog loaded from providers_catalog.json."""

    def __init__(self, version: str, entries: list[ProviderCatalogEntry]) -> None:
        self.version = version
        self._entries = {e.id: e for e in entries}

    @classmethod
    def load(cls, catalog_path: Path = DEFAULT_CATALOG_PATH) -> ProviderCatalog:
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
        cls.validate_raw_catalog(raw)
        entries: list[ProviderCatalogEntry] = []
        for item in raw["providers"]:
            cap_raw = item["capabilities"]
            formats = tuple(AudioFormat(f) for f in cap_raw["supported_audio_formats"])
            cap = ProviderCapabilities(
                streaming_text_input=bool(cap_raw["streaming_text_input"]),
                streaming_audio_output=bool(cap_raw["streaming_audio_output"]),
                cancel=bool(cap_raw["cancel"]),
                word_timestamps=bool(cap_raw["word_timestamps"]),
                supported_audio_formats=formats,
                max_text_length=int(cap_raw["max_text_length"]),
            )
            feat = item["features"]
            entries.append(
                ProviderCatalogEntry(
                    id=item["id"],
                    display_name=item["display_name"],
                    category=item["category"],
                    protocol=item["protocol"],
                    deployment=item["deployment"],
                    models=tuple(item.get("models", [])),
                    capabilities=cap,
                    voice_cloning=bool(feat["voice_cloning"]),
                    emotion_control=bool(feat["emotion_control"]),
                    ssml=bool(feat["ssml"]),
                    languages=tuple(item["languages"]),
                    billing_unit=item["billing"]["unit"],
                    source_repo=item.get("source_repo"),
                )
            )
        return cls(version=raw["version"], entries=entries)

    @staticmethod
    def validate_raw_catalog(raw: dict[str, Any]) -> None:
        if "version" not in raw or "providers" not in raw:
            raise ValueError("Catalog must contain 'version' and 'providers'")
        seen_ids: set[str] = set()
        for p in raw["providers"]:
            pid = p.get("id", "")
            if not pid or pid in seen_ids:
                raise ValueError(f"Duplicate or missing provider id: '{pid}'")
            seen_ids.add(pid)
            if p.get("category") not in VALID_CATEGORIES:
                raise ValueError(f"{pid}: invalid category {p.get('category')}")
            if p.get("protocol") not in VALID_PROTOCOLS:
                raise ValueError(f"{pid}: invalid protocol {p.get('protocol')}")
            if p.get("deployment") not in VALID_DEPLOYMENTS:
                raise ValueError(f"{pid}: invalid deployment {p.get('deployment')}")
            cap = p.get("capabilities", {})
            for req in (
                "streaming_text_input",
                "streaming_audio_output",
                "cancel",
                "word_timestamps",
                "supported_audio_formats",
                "max_text_length",
            ):
                if req not in cap:
                    raise ValueError(f"{pid}: missing capability '{req}'")
            for fmt in cap["supported_audio_formats"]:
                AudioFormat(fmt)

    def get(self, provider_id: str) -> ProviderCatalogEntry:
        return self._entries[provider_id]

    def all(self) -> list[ProviderCatalogEntry]:
        return list(self._entries.values())

    def query(
        self,
        *,
        category: str | None = None,
        deployment: str | None = None,
        mode: ProviderMode | None = None,
        language: str | None = None,
        require_voice_cloning: bool = False,
        require_emotion_control: bool = False,
        require_ssml: bool = False,
        require_word_timestamps: bool = False,
    ) -> list[ProviderCatalogEntry]:
        results: list[ProviderCatalogEntry] = []
        for entry in self._entries.values():
            if category and entry.category != category:
                continue
            if deployment and entry.deployment != deployment:
                continue
            if mode and entry.mode != mode:
                continue
            if language and language not in entry.languages and not any(
                lang.startswith("multilingual") for lang in entry.languages
            ):
                continue
            if require_voice_cloning and not entry.voice_cloning:
                continue
            if require_emotion_control and not entry.emotion_control:
                continue
            if require_ssml and not entry.ssml:
                continue
            if require_word_timestamps and not entry.capabilities.word_timestamps:
                continue
            results.append(entry)
        rank = {
            ProviderMode.NATIVE_BIDIRECTIONAL: 0,
            ProviderMode.SEGMENTED_STREAMING: 1,
            ProviderMode.BATCH: 2,
        }
        results.sort(key=lambda e: (rank[e.mode], e.id))
        return results
