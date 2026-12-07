"""Sandbox tests for v3 Two-Tier Catalog, Decoupled Adapters, and 4-Source Harvester."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from tts_gateway import AudioFormat, ProviderMode, TTSRequestConfig, UnifiedTTSGateway
from tts_gateway.adapters import (
    AdapterFactory,
    HuggingFacePipelineAdapter,
    OpenAICompatAdapter,
    SherpaOnnxAdapter,
)
from tts_gateway.catalog import CatalogRegistry
from tts_gateway.testing import synthesize_pcm_tone

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def _tokens(items: list[str]):
    for it in items:
        yield it


def _load_harvester_module():
    path = PROJECT_ROOT / "scripts" / "harvest_catalog.py"
    spec = importlib.util.spec_from_file_location("harvest_catalog", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV3TwoTierArchitecture(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # 1. Two-Tier Catalog Scale, Referential Integrity & Missing Sectors
    # ------------------------------------------------------------------
    def test_01_two_tier_catalog_scale_and_integrity(self) -> None:
        reg = CatalogRegistry.load()
        stats = reg.stats()
        self.assertGreaterEqual(stats["providers"], 70)
        self.assertGreaterEqual(stats["models"], 200)

        for pid in (
            "hume_ai",
            "inworld_ai",
            "sarvam_ai",
            "supertone",
            "voicevox",
            "mobvoi",
            "databaker",
            "aispeech",
            "zhipu",
            "fal_ai",
            "replicate",
            "deepinfra",
            "siliconflow",
            "infinigence",
            "sherpa_onnx",
            "piper_voices",
            "modelscope_tts",
        ):
            self.assertIsNotNone(reg.get_provider(pid))

        for mid in (
            "elevenlabs/eleven_v3",
            "volcengine/icl-voice-clone",
            "siliconflow/FunAudioLLM/CosyVoice2-0.5B",
            "fal/fal-ai/f5-tts",
            "oss/zonos-v0.1-hybrid",
            "oss/outetts-1.0-1b",
            "oss/llasa-8b",
            "oss/maskgct",
            "oss/megatts3",
            "oss/fireredtts-1s",
            "oss/step-audio-tts-3b",
            "oss/styletts2",
            "oss/parler-tts-mini-v1",
            "oss/bark-large",
            "oss/openvoice-v2",
            "sherpa-onnx/vits-piper-zh_CN-huayan-medium",
        ):
            self.assertIsNotNone(reg.get_model(mid))

    # ------------------------------------------------------------------
    # 2. Single OpenAICompatAdapter Lighting Up Multiple Vendors via Config
    # ------------------------------------------------------------------
    async def test_02_openai_compat_adapter_multi_vendor_fanout(self) -> None:
        captured_requests: list[dict] = []
        pcm = synthesize_pcm_tone(1200, sample_rate=24000)

        class MockOpenAICompatServer(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_requests.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm)))
                self.end_headers()
                self.wfile.write(pcm)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAICompatServer)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        try:
            reg = CatalogRegistry.load()
            factory = AdapterFactory(reg)
            gw = UnifiedTTSGateway()

            target_models = [
                "siliconflow/FunAudioLLM/CosyVoice2-0.5B",
                "deepinfra/hexgrad/Kokoro-82M",
                "stepfun/step-tts-vivid",
            ]
            async with httpx.AsyncClient() as client:
                for mid in target_models:
                    adapter = factory.create_for_model(
                        mid,
                        api_key="demo-key",
                        base_url_override=f"http://127.0.0.1:{port}/v1",
                        extra_kwargs={"client": client},
                    )
                    self.assertIsInstance(adapter, OpenAICompatAdapter)
                    gw.register(adapter)

                cfg = TTSRequestConfig(
                    voice="alex",
                    audio_format=AudioFormat.PCM_24KHZ_16BIT,
                    extra_params={"emotion": "happy", "reference_audio": "s3://ref.wav"},
                )
                for mid in target_models:
                    frames = [f async for f in gw.stream(_tokens(["配置驱动复用测试。"]), cfg, provider=mid)]
                    self.assertEqual(sum(len(f.data) for f in frames), len(pcm))

            self.assertEqual(len(captured_requests), 3)
            self.assertEqual(captured_requests[0]["model"], "FunAudioLLM/CosyVoice2-0.5B")
            self.assertEqual(captured_requests[1]["model"], "hexgrad/Kokoro-82M")
            self.assertEqual(captured_requests[2]["model"], "step-tts-vivid")
        finally:
            httpd.shutdown()
            httpd.server_close()

    # ------------------------------------------------------------------
    # 3. Single SherpaOnnxAdapter & HuggingFacePipelineAdapter Multi-Weight Reuse
    # ------------------------------------------------------------------
    async def test_03_runtime_adapters_manage_multiple_weights(self) -> None:
        reg = CatalogRegistry.load()
        factory = AdapterFactory(reg)
        gw = UnifiedTTSGateway()

        def fake_onnx_synth(model_id: str, text: str, cfg: TTSRequestConfig) -> bytes:
            return synthesize_pcm_tone(1600, sample_rate=cfg.audio_format.sample_rate)

        def fake_hf_synth(hf_repo: str, text: str, cfg: TTSRequestConfig) -> bytes:
            return synthesize_pcm_tone(2000, sample_rate=cfg.audio_format.sample_rate)

        for mid in (
            "sherpa-onnx/vits-piper-zh_CN-huayan-medium",
            "sherpa-onnx/kokoro-multi-lang-v1_0",
        ):
            adapter = factory.create_for_model(mid, extra_kwargs={"synthesis_fn": fake_onnx_synth})
            self.assertIsInstance(adapter, SherpaOnnxAdapter)
            gw.register(adapter)

        for mid in ("oss/parler-tts-mini-v1", "oss/bark-large"):
            adapter = factory.create_for_model(mid, extra_kwargs={"synthesis_fn": fake_hf_synth})
            self.assertIsInstance(adapter, HuggingFacePipelineAdapter)
            gw.register(adapter)

        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT, chunk_size_bytes=1024)
        onnx_frames = [
            f
            async for f in gw.stream(
                _tokens(["Sherpa-ONNX 端侧复用测试。"]),
                cfg,
                provider="sherpa-onnx/vits-piper-zh_CN-huayan-medium",
            )
        ]
        self.assertGreater(len(onnx_frames), 1)
        self.assertEqual(onnx_frames[0].mode, ProviderMode.SEGMENTED_STREAMING)

        hf_frames = [
            f async for f in gw.stream(_tokens(["Hugging Face pipeline fallback test."]), cfg, provider="oss/bark-large")
        ]
        self.assertGreater(len(hf_frames), 1)
        self.assertEqual(hf_frames[0].mode, ProviderMode.BATCH)

    # ------------------------------------------------------------------
    # 4. ModelScope API & Pipecat/LiveKit GitHub Plugin Tree Parsers
    # ------------------------------------------------------------------
    def test_04_modelscope_and_pipecat_parsers(self) -> None:
        mod = _load_harvester_module()

        # Test ModelScope parser + min_downloads filter
        ms_payload = {
            "Data": {
                "Model": {
                    "Models": [
                        {"Path": "iic", "Name": "CosyVoice2-0.5B", "ChineseName": "CosyVoice2", "Downloads": 12000},
                        {"Path": "test", "Name": "tiny-low-dl", "Downloads": 5},  # filtered out
                    ]
                }
            }
        }
        ms_models = mod.transform_modelscope_models(ms_payload, min_downloads=50)
        self.assertEqual(len(ms_models), 1)
        self.assertEqual(ms_models[0]["model_id"], "modelscope/iic/CosyVoice2-0.5B")
        self.assertEqual(ms_models[0]["provider_id"], "modelscope_tts")

        # Test Pipecat + LiveKit GitHub tree parser + alias normalization
        pipecat_tree = [
            {"path": "src/pipecat/services/azure/tts.py"},    # maps to azure_speech
            {"path": "src/pipecat/services/gradium/tts.py"},  # new vendor
            {"path": "src/pipecat/services/cartesia/stt.py"}, # non-TTS ignored
            {"path": "src/pipecat/services/base/tts.py"},     # ignored dir
        ]
        livekit_tree = [
            {"path": "livekit-plugins/livekit-plugins-aws/livekit/plugins/aws/tts.py"},  # maps to aws_polly
            {"path": "livekit-plugins/livekit-plugins-spitch/livekit/plugins/spitch/tts.py"},  # new vendor
        ]
        parsed = mod.parse_framework_plugin_trees(pipecat_tree, livekit_tree)
        ids = {p["id"] for p in parsed}
        self.assertEqual(ids, {"azure_speech", "gradium", "aws_polly", "spitch"})

    # ------------------------------------------------------------------
    # 5. End-to-End 4-Source Harvester CLI Merge Simulation
    # ------------------------------------------------------------------
    def test_05_four_source_harvester_cli_merge(self) -> None:
        script = PROJECT_ROOT / "scripts" / "harvest_catalog.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--fixture-test"],
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(proc.stdout)
        # 40 HF + 40 Piper + 2 ModelScope = 82 newly added models
        self.assertEqual(summary["harvested_model_candidates"], 82)
        self.assertEqual(summary["newly_added_models"], 82)
        # 5 framework plugin matches: elevenlabs/azure_speech/cartesia already exist -> 3 new (gradium, asyncai, spitch)
        self.assertEqual(summary["harvested_provider_candidates"], 6)
        self.assertEqual(summary["newly_added_providers"], 3)
        self.assertFalse(summary["persisted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
