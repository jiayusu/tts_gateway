#!/usr/bin/env python3
"""Weekly automated TTS ecosystem tracker (Hugging Face + GitHub + Pipecat/LiveKit).

Usage:
    python3 scripts/track_tts_ecosystem.py --output report.json
    python3 scripts/track_tts_ecosystem.py --dry-run-fixture   # offline sandbox verification
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

HF_TRENDING_TTS_URL = (
    "https://huggingface.co/api/models?pipeline_tag=text-to-speech&sort=trending&limit=30"
)
GH_TTS_REPOS_URL = (
    "https://api.github.com/search/repositories?q=topic:text-to-speech&sort=stars&order=desc&per_page=20"
)
GH_FRAMEWORK_RELEASES = (
    "https://api.github.com/repos/pipecat-ai/pipecat/releases/latest",
    "https://api.github.com/repos/livekit/agents/releases/latest",
)
USER_AGENT = "unified-tts-gateway-tracker/1.0"


@dataclass
class DiscoveryReport:
    generated_at: str
    new_hf_models: list[dict[str, Any]]
    new_github_repos: list[dict[str, Any]]
    framework_releases: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "new_hf_models": self.new_hf_models,
            "new_github_repos": self.new_github_repos,
            "framework_releases": self.framework_releases,
        }


def load_known_repos(catalog_path: Path) -> set[str]:
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    known: set[str] = set()
    for p in raw.get("providers", []):
        if p.get("source_repo"):
            known.add(p["source_repo"].lower())
        known.add(p["id"].lower())
        for m in p.get("models", []):
            known.add(m.lower())
    return known


def diff_ecosystem(
    known_tokens: set[str],
    hf_models: list[dict[str, Any]],
    gh_repos: list[dict[str, Any]],
    releases: list[dict[str, Any]],
) -> DiscoveryReport:
    new_hf = []
    for item in hf_models:
        model_id = str(item.get("id") or item.get("modelId") or "")
        tail = model_id.split("/")[-1].lower()
        if model_id.lower() not in known_tokens and tail not in known_tokens:
            new_hf.append(
                {
                    "model_id": model_id,
                    "downloads": item.get("downloads", 0),
                    "likes": item.get("likes", 0),
                    "trending_score": item.get("trendingScore", 0),
                }
            )

    new_gh = []
    for repo in gh_repos:
        full_name = str(repo.get("full_name", ""))
        if full_name.lower() not in known_tokens:
            new_gh.append(
                {
                    "repo": full_name,
                    "stars": repo.get("stargazers_count", 0),
                    "description": repo.get("description", ""),
                }
            )

    return DiscoveryReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        new_hf_models=new_hf,
        new_github_repos=new_gh,
        framework_releases=releases,
    )


def fetch_live_ecosystem(timeout_s: float = 15.0) -> tuple[list[dict], list[dict], list[dict]]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    with httpx.Client(timeout=timeout_s, headers=headers) as client:
        hf_resp = client.get(HF_TRENDING_TTS_URL)
        hf_resp.raise_for_status()
        hf_models = hf_resp.json()

        gh_resp = client.get(GH_TTS_REPOS_URL)
        gh_resp.raise_for_status()
        gh_repos = gh_resp.json().get("items", [])

        releases = []
        for url in GH_FRAMEWORK_RELEASES:
            r = client.get(url)
            if r.status_code == 200:
                data = r.json()
                releases.append(
                    {
                        "repo": url.split("/repos/")[1].split("/releases")[0],
                        "tag": data.get("tag_name"),
                        "published_at": data.get("published_at"),
                        "url": data.get("html_url"),
                    }
                )
    return hf_models, gh_repos, releases


def main() -> None:
    parser = argparse.ArgumentParser(description="Track new commercial TTS plugins & open-source TTS models.")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "tts_gateway" / "catalog" / "providers_catalog.json",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run-fixture", action="store_true")
    args = parser.parse_args()

    known = load_known_repos(args.catalog)
    if args.dry_run_fixture:
        hf_models = [
            {"id": "hexgrad/Kokoro-82M", "downloads": 500000, "likes": 1200, "trendingScore": 95},
            {"id": "newlab/UltraFast-TTS-v3", "downloads": 42000, "likes": 310, "trendingScore": 88},
        ]
        gh_repos = [
            {"full_name": "FunAudioLLM/CosyVoice", "stargazers_count": 15000, "description": "CosyVoice"},
            {"full_name": "acme-voice/flash-tts-rs", "stargazers_count": 2100, "description": "Rust TTS"},
        ]
        releases = [{"repo": "pipecat-ai/pipecat", "tag": "v0.0.99", "published_at": "2026-12-01T00:00:00Z"}]
    else:
        hf_models, gh_repos, releases = fetch_live_ecosystem()

    report = diff_ecosystem(known, hf_models, gh_repos, releases)
    output_text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output_text, encoding="utf-8")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
