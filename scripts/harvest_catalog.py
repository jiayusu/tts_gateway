#!/usr/bin/env python3
"""Programmatic Multi-Source TTS Catalog Harvester:
  1. Hugging Face Hub API (`pipeline_tag=text-to-speech`)
  2. Piper / Sherpa-ONNX official `voices.json`
  3. ModelScope (魔搭社区) TTS API (`tasks=text-to-speech`)
  4. GitHub `pipecat-ai/pipecat` & `livekit/agents` plugin directory tree parsers

Non-destructively merges newly discovered commercial vendors into `providers.json`
and newly discovered models/checkpoints into `models.json`:
  - Preserves all existing `verified` records untouched.
  - Tags newly harvested providers as `planned` and models as `community`.

Usage:
  python3 scripts/harvest_catalog.py --live --hf-limit 300 --ms-limit 100 --write
  python3 scripts/harvest_catalog.py --fixture-test   # offline sandbox verification
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

CATALOG_DIR = Path(__file__).resolve().parent.parent / "tts_gateway" / "catalog"
USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

# Known alias normalization from Pipecat/LiveKit plugin folder names to canonical provider IDs
PLUGIN_VENDOR_ALIASES: dict[str, str] = {
    "aws": "aws_polly",
    "azure": "azure_speech",
    "google": "google_cloud",
    "fish": "fish_audio",
    "hume": "hume_ai",
    "inworld": "inworld_ai",
    "rime": "rime_ai",
    "sarvam": "sarvam_ai",
    "camb": "camb_ai",
    "resemble": "resemble_ai",
    "murf": "murf_ai",
    "smallest": "smallest_ai",
    "fal": "fal_ai",
    "together": "together_ai",
    "groq": "groq_tts",
    "xai": "xai_voice",
}

# Ignore non-vendor utility/base directories inside pipecat/services/
IGNORED_SERVICE_DIRS = {"__pycache__", "ai_services", "utils", "base", "test", "tests"}


def merge_harvested_providers(
    existing_providers: list[dict[str, Any]],
    harvested_providers: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Merge newly discovered commercial vendors into providers.json without clobbering existing ones."""
    by_id = {p["id"]: p for p in existing_providers}
    added = 0
    for item in harvested_providers:
        pid = item["id"]
        if pid in by_id:
            continue
        by_id[pid] = item
        added += 1
    return list(by_id.values()), added


def merge_harvested_models(
    existing_models: list[dict[str, Any]],
    harvested: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Merge harvested model entries without overwriting existing verified records."""
    by_id = {m["model_id"]: m for m in existing_models}
    added = 0
    for item in harvested:
        mid = item["model_id"]
        if mid in by_id:
            if by_id[mid].get("integration_status") == "verified":
                continue
            by_id[mid].update(item)
        else:
            by_id[mid] = item
            added += 1
    return list(by_id.values()), added


# ---------------------------------------------------------------------------
# 1. Hugging Face Hub Transformer
# ---------------------------------------------------------------------------
def transform_hf_models(hf_items: list[dict[str, Any]], min_downloads: int = 100) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in hf_items:
        repo_id = str(item.get("id") or item.get("modelId") or "")
        downloads = int(item.get("downloads", 0))
        if not repo_id or downloads < min_downloads:
            continue
        out.append(
            {
                "model_id": f"hf/{repo_id}",
                "provider_id": "huggingface_tts",
                "display_name": repo_id.split("/")[-1],
                "architecture": item.get("library_name") or "hf-tts",
                "adapter_family": "hf_pipeline",
                "integration_status": "community",
                "capabilities": {
                    "streaming_text_input": False,
                    "streaming_audio_output": False,
                    "cancel": False,
                    "word_timestamps": False,
                    "supported_audio_formats": ["pcm_24000_s16le", "wav_24000"],
                    "max_text_length": 600,
                },
                "features": {"voice_cloning": False, "emotion_control": False, "ssml": False},
                "languages": ["multilingual"],
                "billing_unit": "self_hosted_gpu",
                "source_repo": repo_id,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 2. Piper / Sherpa-ONNX Voices Transformer
# ---------------------------------------------------------------------------
def transform_piper_voices(voices_json: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, meta in voices_json.items():
        lang = meta.get("language", {}).get("code", "en")
        out.append(
            {
                "model_id": f"sherpa-onnx/vits-piper-{key}",
                "provider_id": "piper_voices",
                "display_name": f"Piper {key}",
                "architecture": "Piper VITS",
                "adapter_family": "sherpa_onnx",
                "integration_status": "community",
                "capabilities": {
                    "streaming_text_input": False,
                    "streaming_audio_output": True,
                    "cancel": True,
                    "word_timestamps": False,
                    "supported_audio_formats": ["pcm_16000_s16le", "pcm_24000_s16le", "wav_24000"],
                    "max_text_length": 1000,
                },
                "features": {"voice_cloning": False, "emotion_control": False, "ssml": False},
                "languages": [lang],
                "billing_unit": "self_hosted_cpu",
                "source_repo": "rhasspy/piper-voices",
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3. ModelScope (魔搭社区) API Parser
# ---------------------------------------------------------------------------
def transform_modelscope_models(
    ms_payload: dict[str, Any], min_downloads: int = 50
) -> list[dict[str, Any]]:
    """Parse ModelScope `/api/v1/dolphin/models` JSON response into ModelRecords."""
    models_list = ms_payload.get("Data", {}).get("Model", {}).get("Models", [])
    if not models_list and isinstance(ms_payload.get("Models"), list):
        models_list = ms_payload["Models"]

    out: list[dict[str, Any]] = []
    for item in models_list:
        org = str(item.get("Path") or item.get("Organization", {}).get("Name") or "").strip()
        name = str(item.get("Name") or "").strip()
        downloads = int(item.get("Downloads", 0))
        if not name or downloads < min_downloads:
            continue
        repo_id = f"{org}/{name}" if org else name
        display = str(item.get("ChineseName") or name).strip()
        out.append(
            {
                "model_id": f"modelscope/{repo_id}",
                "provider_id": "modelscope_tts",
                "display_name": display,
                "architecture": str(item.get("Frameworks") or "modelscope-tts"),
                "adapter_family": "oss_docker_worker",
                "integration_status": "community",
                "capabilities": {
                    "streaming_text_input": False,
                    "streaming_audio_output": False,
                    "cancel": False,
                    "word_timestamps": False,
                    "supported_audio_formats": ["pcm_24000_s16le", "wav_24000"],
                    "max_text_length": 800,
                },
                "features": {"voice_cloning": False, "emotion_control": False, "ssml": False},
                "languages": ["zh", "en"],
                "billing_unit": "self_hosted_gpu",
                "source_repo": f"modelscope:{repo_id}",
            }
        )
    return out


# ---------------------------------------------------------------------------
# 4. GitHub `pipecat-ai/pipecat` & `livekit/agents` Plugin Directory Parser
# ---------------------------------------------------------------------------
_PIPECAT_TTS_PATH_RE = re.compile(r"^src/pipecat/services/([a-zA-Z0-9_\-]+)/tts\.py$")
_LIVEKIT_TTS_PATH_RE = re.compile(
    r"^livekit-plugins/livekit-plugins-([a-zA-Z0-9_\-]+)/livekit/plugins/[a-zA-Z0-9_\-]+/tts\.py$"
)


def parse_framework_plugin_trees(
    pipecat_tree: list[dict[str, Any]],
    livekit_tree: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract commercial TTS vendor slugs from GitHub Git Trees API responses."""
    discovered: dict[str, dict[str, Any]] = {}

    def register_vendor(raw_slug: str, source_framework: str, source_path: str) -> None:
        slug = raw_slug.lower().replace("-", "_")
        if slug in IGNORED_SERVICE_DIRS:
            return
        canonical_id = PLUGIN_VENDOR_ALIASES.get(slug, slug)
        if canonical_id in discovered:
            if source_framework not in discovered[canonical_id]["discovered_in"]:
                discovered[canonical_id]["discovered_in"].append(source_framework)
            return
        discovered[canonical_id] = {
            "id": canonical_id,
            "display_name": f"{raw_slug.replace('_', ' ').title()} (via {source_framework})",
            "category": "overseas_ai_native",
            "region": "global",
            "adapter_family": "generic_ws_duplex",
            "integration_status": "planned",
            "auth_type": "api_key_header",
            "base_url": "",
            "discovered_in": [source_framework],
            "reference_plugin_path": source_path,
        }

    for node in pipecat_tree:
        path = str(node.get("path", ""))
        m = _PIPECAT_TTS_PATH_RE.match(path)
        if m:
            register_vendor(m.group(1), "pipecat-ai/pipecat", path)

    for node in livekit_tree or []:
        path = str(node.get("path", ""))
        m = _LIVEKIT_TTS_PATH_RE.match(path)
        if m:
            register_vendor(m.group(1), "livekit/agents", path)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# Live Network Fetcher
# ---------------------------------------------------------------------------
def harvest_live(
    hf_limit: int = 300,
    ms_limit: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    gh_headers = dict(headers)
    if os.environ.get("GITHUB_TOKEN"):
        gh_headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"

    harvested_providers: list[dict[str, Any]] = []
    harvested_models: list[dict[str, Any]] = []

    with httpx.Client(timeout=20.0, headers=headers) as client:
        # 1) Hugging Face Hub TTS
        r = client.get(
            f"https://huggingface.co/api/models?pipeline_tag=text-to-speech&sort=downloads&direction=-1&limit={hf_limit}"
        )
        r.raise_for_status()
        harvested_models.extend(transform_hf_models(r.json(), min_downloads=500))

        # 2) Piper Voices ONNX manifest
        pv = client.get("https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json")
        if pv.status_code == 200:
            harvested_models.extend(transform_piper_voices(pv.json()))

        # 3) ModelScope (魔搭社区) TTS API
        ms_body = {
            "PageSize": min(ms_limit, 100),
            "PageNumber": 1,
            "SortBy": "DownloadsCount",
            "Target": "",
            "SingleCriterion": [
                {"category": "tasks", "DateType": "string", "predicate": "contains", "StringValue": "text-to-speech"}
            ],
        }
        ms_resp = client.put("https://modelscope.cn/api/v1/dolphin/models", json=ms_body)
        if ms_resp.status_code == 200:
            harvested_models.extend(transform_modelscope_models(ms_resp.json(), min_downloads=100))

        # 4) GitHub pipecat-ai/pipecat & livekit/agents plugin directories
        pc_resp = client.get(
            "https://api.github.com/repos/pipecat-ai/pipecat/git/trees/main?recursive=1",
            headers=gh_headers,
        )
        pc_tree = pc_resp.json().get("tree", []) if pc_resp.status_code == 200 else []

        lk_resp = client.get(
            "https://api.github.com/repos/livekit/agents/git/trees/main?recursive=1",
            headers=gh_headers,
        )
        lk_tree = lk_resp.json().get("tree", []) if lk_resp.status_code == 200 else []
        harvested_providers.extend(parse_framework_plugin_trees(pc_tree, lk_tree))

    return harvested_providers, harvested_models


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Programmatically harvest TTS providers & models from HF, Piper, ModelScope, Pipecat & LiveKit."
    )
    parser.add_argument("--live", action="store_true", help="Fetch live from all 4 upstream sources")
    parser.add_argument("--hf-limit", type=int, default=300)
    parser.add_argument("--ms-limit", type=int, default=100)
    parser.add_argument("--fixture-test", action="store_true", help="Run offline multi-source merge simulation")
    parser.add_argument("--write", action="store_true", help="Persist merged catalog to providers.json & models.json")
    args = parser.parse_args()

    providers_path = CATALOG_DIR / "providers.json"
    models_path = CATALOG_DIR / "models.json"
    p_raw = json.loads(providers_path.read_text(encoding="utf-8"))
    m_raw = json.loads(models_path.read_text(encoding="utf-8"))

    if args.fixture_test:
        hf_sample = [
            {"id": f"community/tts-model-{i}", "downloads": 1000 + i * 50, "library_name": "transformers"}
            for i in range(40)
        ]
        piper_sample = {f"lang{i}_voice-medium": {"language": {"code": f"l{i}"}} for i in range(40)}
        ms_sample = {
            "Data": {
                "Model": {
                    "Models": [
                        {
                            "Path": "iic",
                            "Name": "CosyVoice2-0.5B-ModelScope",
                            "ChineseName": "CosyVoice2-0.5B 魔搭权重",
                            "Downloads": 85000,
                            "Frameworks": "PyTorch",
                        },
                        {
                            "Path": "speech_tts",
                            "Name": "sambert-hifigan-zh-cn",
                            "ChineseName": "Sambert-HiFiGAN 中文语音合成",
                            "Downloads": 42000,
                            "Frameworks": "PyTorch",
                        },
                    ]
                }
            }
        }
        pipecat_tree_sample = [
            {"path": "src/pipecat/services/elevenlabs/tts.py"},  # already exists -> skipped
            {"path": "src/pipecat/services/azure/tts.py"},       # alias azure_speech -> skipped
            {"path": "src/pipecat/services/gradium/tts.py"},     # NEW vendor!
            {"path": "src/pipecat/services/asyncai/tts.py"},     # NEW vendor!
            {"path": "src/pipecat/services/cartesia/stt.py"},    # non-TTS -> ignored
        ]
        livekit_tree_sample = [
            {"path": "livekit-plugins/livekit-plugins-cartesia/livekit/plugins/cartesia/tts.py"},  # exists
            {"path": "livekit-plugins/livekit-plugins-spitch/livekit/plugins/spitch/tts.py"},      # NEW vendor!
        ]
        harvested_providers = parse_framework_plugin_trees(pipecat_tree_sample, livekit_tree_sample)
        harvested_models = (
            transform_hf_models(hf_sample)
            + transform_piper_voices(piper_sample)
            + transform_modelscope_models(ms_sample)
        )
    elif args.live:
        harvested_providers, harvested_models = harvest_live(hf_limit=args.hf_limit, ms_limit=args.ms_limit)
    else:
        harvested_providers, harvested_models = [], []

    merged_providers, added_providers = merge_harvested_providers(p_raw["providers"], harvested_providers)
    merged_models, added_models = merge_harvested_models(m_raw["models"], harvested_models)

    if args.write and added_providers > 0:
        p_raw["providers"] = merged_providers
        p_raw["count"] = len(merged_providers)
        providers_path.write_text(json.dumps(p_raw, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write and added_models > 0:
        m_raw["models"] = merged_models
        m_raw["count"] = len(merged_models)
        models_path.write_text(json.dumps(m_raw, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "existing_providers": len(p_raw["providers"]),
                "harvested_provider_candidates": len(harvested_providers),
                "newly_added_providers": added_providers,
                "total_providers_after_merge": len(merged_providers),
                "existing_models": len(m_raw["models"]),
                "harvested_model_candidates": len(harvested_models),
                "newly_added_models": added_models,
                "total_models_after_merge": len(merged_models),
                "persisted": bool(args.write),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
