"""Sandbox tests for v2 Platform Extensions: Catalog, FFmpeg Transcoder, OpenAI Server, OSS Worker, and Tracker."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx

from tts_gateway import (
    AudioFormat,
    AudioTranscoder,
    OpenAICompatibleTTSServer,
    ProviderCatalog,
    ProviderMode,
    TTSRequestConfig,
    UnifiedTTSGateway,
)
from tts_gateway.providers import OpenSourceWorkerProvider
from tts_gateway.testing import MockBidirectionalProvider, synthesize_pcm_tone

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def _token_gen(items: list[str]):
    for it in items:
        yield it


class TestV2PlatformExtensions(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # 1. Unified 38-Entry Capability Catalog & Multi-Dimensional Routing
    # ------------------------------------------------------------------
    def test_01_catalog_schema_and_38_entries(self) -> None:
        catalog = ProviderCatalog.load()
        entries = catalog.all()
        self.assertEqual(len(entries), 38)

        # Verify all 6 categories are populated
        categories = {e.category for e in entries}
        self.assertEqual(
            categories,
            {
                "overseas_ai_native",
                "cn_llm_voice",
                "public_cloud",
                "llm_native_voice",
                "oss_zh_multilingual",
                "oss_en_international",
            },
        )

        # Query Chinese + Voice Cloning + Emotion Control
        zh_expressive = catalog.query(
            language="zh", require_voice_cloning=True, require_emotion_control=True
        )
        zh_ids = [e.id for e in zh_expressive]
        self.assertIn("volcengine_doubao", zh_ids)
        self.assertIn("dashscope_cosyvoice", zh_ids)
        self.assertIn("oss_cosyvoice", zh_ids)
        self.assertIn("oss_fish_speech", zh_ids)
        # Native bidirectional providers must be ranked first
        self.assertEqual(zh_expressive[0].mode, ProviderMode.NATIVE_BIDIRECTIONAL)

        # Verify all OSS entries use docker_microservice isolation
        oss_entries = catalog.query(deployment="docker_microservice")
        self.assertEqual(len(oss_entries), 15)
        self.assertTrue(all(e.source_repo for e in oss_entries))

    # ------------------------------------------------------------------
    # 2. Real FFmpeg Transcoding in Sandbox (PCM -> WAV / MP3 / OGG_OPUS)
    # ------------------------------------------------------------------
    async def test_02_ffmpeg_real_transcoding(self) -> None:
        transcoder = AudioTranscoder()
        self.assertTrue(transcoder.available, "FFmpeg must be available in sandbox")
        pcm_24k = synthesize_pcm_tone(4800, sample_rate=24000, freq_hz=440.0)  # 200ms

        wav_bytes = await transcoder.transcode(pcm_24k, AudioFormat.PCM_24KHZ_16BIT, AudioFormat.WAV_24KHZ)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav_bytes[:16])

        mp3_bytes = await transcoder.transcode(pcm_24k, AudioFormat.PCM_24KHZ_16BIT, AudioFormat.MP3_128KBPS)
        self.assertGreater(len(mp3_bytes), 200)
        self.assertTrue(mp3_bytes.startswith(b"ID3") or mp3_bytes[:2] in (b"\xff\xfb", b"\xff\xf3"))

        ogg_bytes = await transcoder.transcode(pcm_24k, AudioFormat.PCM_24KHZ_16BIT, AudioFormat.OGG_OPUS)
        self.assertTrue(ogg_bytes.startswith(b"OggS"))

    # ------------------------------------------------------------------
    # 3. OpenAI `/v1/audio/speech` Compatible Server + extra_body + Auto Transcode
    # ------------------------------------------------------------------
    async def test_03_openai_compatible_server_and_auto_transcode(self) -> None:
        gw = UnifiedTTSGateway()
        # MockBidirectionalProvider supports PCM & MP3, NOT WAV -> triggers auto FFmpeg transcode
        gw.register(MockBidirectionalProvider("primary_bidi", first_chunk_delay_s=0.002))

        server = OpenAICompatibleTTSServer(gw, default_provider="primary_bidi")
        server.start()
        try:
            async with httpx.AsyncClient() as client:
                # 1) Capabilities endpoint
                cap_resp = await client.get(f"{server.base_url}/v1/tts/capabilities")
                self.assertEqual(cap_resp.status_code, 200)
                self.assertIn("primary_bidi", cap_resp.json()["providers"])

                # 2) Catalog endpoint
                cat_resp = await client.get(f"{server.base_url}/v1/tts/catalog")
                self.assertEqual(cat_resp.status_code, 200)
                self.assertEqual(cat_resp.json()["count"], 38)

                # 3) OpenAI /v1/audio/speech with extra_body & WAV auto-transcoding
                speech_resp = await client.post(
                    f"{server.base_url}/v1/audio/speech",
                    json={
                        "model": "gpt-4o-mini-tts",
                        "voice": "alloy",
                        "input": "你好，这是 OpenAI 兼容协议与自动转码测试。",
                        "response_format": "wav",
                        "speed": 1.0,
                        "extra_body": {
                            "provider": "primary_bidi",
                            "emotion": "cheerful",
                            "reference_audio": "https://example.com/ref.wav",
                            "ssml": False,
                        },
                    },
                )
                self.assertEqual(speech_resp.status_code, 200)
                self.assertEqual(speech_resp.headers.get("content-type"), "audio/wav")
                self.assertEqual(speech_resp.headers.get("x-tts-provider"), "primary_bidi")
                self.assertEqual(speech_resp.headers.get("x-tts-transcoded"), "true")
                self.assertTrue(speech_resp.content.startswith(b"RIFF"))
        finally:
            server.stop()

    # ------------------------------------------------------------------
    # 4. Containerized Open-Source Worker Microservice Round-Trip
    # ------------------------------------------------------------------
    async def test_04_containerized_oss_worker_live_roundtrip(self) -> None:
        worker_path = PROJECT_ROOT / "docker" / "oss_worker_template" / "worker_server.py"
        spec = importlib.util.spec_from_file_location("oss_worker_server", worker_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), mod.OSSWorkerHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        try:
            catalog = ProviderCatalog.load()
            kokoro_entry = catalog.get("oss_kokoro")  # segmented streaming
            f5_entry = catalog.get("oss_f5_tts")      # batch

            async with httpx.AsyncClient() as client:
                health = await client.get(f"http://127.0.0.1:{port}/health")
                self.assertEqual(health.status_code, 200)

                gw = UnifiedTTSGateway()
                gw.register(
                    OpenSourceWorkerProvider.from_catalog_entry(
                        kokoro_entry, worker_url=f"http://127.0.0.1:{port}", client=client
                    )
                )
                gw.register(
                    OpenSourceWorkerProvider.from_catalog_entry(
                        f5_entry, worker_url=f"http://127.0.0.1:{port}", client=client
                    )
                )

                cfg = TTSRequestConfig(
                    voice="af_heart",
                    audio_format=AudioFormat.PCM_24KHZ_16BIT,
                    extra_params={"reference_audio": "s3://voices/sample.wav", "emotion": "calm"},
                )
                kokoro_frames = [
                    f async for f in gw.stream(_token_gen(["Kokoro container streaming test."]), cfg, provider="oss_kokoro")
                ]
                self.assertGreater(len(kokoro_frames), 0)
                self.assertEqual(kokoro_frames[0].mode, ProviderMode.SEGMENTED_STREAMING)

                f5_frames = [
                    f async for f in gw.stream(_token_gen(["F5-TTS 容器批量降级测试。"]), cfg, provider="oss_f5_tts")
                ]
                self.assertGreater(len(f5_frames), 0)
                self.assertEqual(f5_frames[0].mode, ProviderMode.BATCH)
        finally:
            httpd.shutdown()
            httpd.server_close()

    # ------------------------------------------------------------------
    # 5. Automated Ecosystem Tracker Diffing (HF + GitHub)
    # ------------------------------------------------------------------
    def test_05_ecosystem_tracker_diffing(self) -> None:
        script = PROJECT_ROOT / "scripts" / "track_tts_ecosystem.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--dry-run-fixture"],
            capture_output=True,
            text=True,
            check=True,
        )
        report = json.loads(proc.stdout)
        # Known models (hexgrad/Kokoro-82M, FunAudioLLM/CosyVoice) must be filtered out
        hf_ids = [m["model_id"] for m in report["new_hf_models"]]
        gh_repos = [r["repo"] for r in report["new_github_repos"]]
        self.assertEqual(hf_ids, ["newlab/UltraFast-TTS-v3"])
        self.assertEqual(gh_repos, ["acme-voice/flash-tts-rs"])
        self.assertEqual(len(report["framework_releases"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
