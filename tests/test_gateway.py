"""Comprehensive sandbox test suite for UnifiedTTSGateway."""

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

import httpx

from tts_gateway import (
    AllProvidersFailedError,
    AudioFormat,
    GatewayConfig,
    ProviderMode,
    SegmenterConfig,
    StreamingTextSegmenter,
    TTSRequestConfig,
    UnifiedTTSGateway,
    UnsupportedCapabilityError,
)
from tts_gateway.providers import (
    AzureSpeechTTSProvider,
    CartesiaSonicProvider,
    DashScopeCosyVoiceProvider,
    ElevenLabsBidirectionalProvider,
    FishAudioProvider,
    GoogleCloudTTSBatchProvider,
    LocalBatchTTSProvider,
    MiniMaxStreamingProvider,
    OpenAITTSProvider,
    VolcengineBidirectionalProvider,
)
from tts_gateway.testing import (
    MockBatchProvider,
    MockBidirectionalProvider,
    MockSegmentedStreamingProvider,
    synthesize_pcm_tone,
)


async def token_stream(tokens: list[str], delay_s: float = 0.005):
    for tok in tokens:
        await asyncio.sleep(delay_s)
        yield tok


class _InMemoryWebSocket:
    """In-memory WebSocket transport to verify real ElevenLabs/Cartesia protocol framing."""

    def __init__(self, protocol: str) -> None:
        self.protocol = protocol
        self.sent_messages: list[dict] = []
        self._incoming: asyncio.Queue[str] = asyncio.Queue()
        self.closed = False

    async def send(self, data: str | bytes) -> None:
        msg = json.loads(data if isinstance(data, str) else data.decode("utf-8"))
        self.sent_messages.append(msg)
        pcm = synthesize_pcm_tone(240, sample_rate=24000)
        b64 = base64.b64encode(pcm).decode("ascii")

        if self.protocol == "elevenlabs":
            text = msg.get("text", "")
            if text == "":
                await self._incoming.put(json.dumps({"isFinal": True}))
            elif text.strip():
                await self._incoming.put(
                    json.dumps(
                        {
                            "audio": b64,
                            "normalizedAlignment": {
                                "chars": list(text),
                                "charStartTimesMs": [i * 20 for i in range(len(text))],
                                "charDurationsMs": [20 for _ in range(len(text))],
                            },
                        }
                    )
                )
        elif self.protocol == "cartesia":
            if msg.get("cancel"):
                await self._incoming.put(json.dumps({"type": "done"}))
            elif msg.get("continue") is False:
                await self._incoming.put(json.dumps({"type": "done"}))
            elif msg.get("transcript"):
                await self._incoming.put(json.dumps({"type": "chunk", "data": b64}))
                if msg.get("add_timestamps"):
                    await self._incoming.put(
                        json.dumps(
                            {
                                "type": "timestamps",
                                "word_timestamps": {
                                    "words": [msg["transcript"]],
                                    "start": [0.0],
                                    "end": [0.05],
                                },
                            }
                        )
                    )

    async def recv(self) -> str:
        return await self._incoming.get()

    async def close(self) -> None:
        self.closed = True


class TestUnifiedTTSGateway(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # 1. Capability Matrix & Mode Classification for all 10 Vendors
    # ------------------------------------------------------------------
    def test_01_all_mainstream_provider_capabilities(self) -> None:
        providers = [
            ElevenLabsBidirectionalProvider(api_key="test"),
            CartesiaSonicProvider(api_key="test"),
            VolcengineBidirectionalProvider(app_id="app", access_token="tok"),
            DashScopeCosyVoiceProvider(api_key="test"),
            OpenAITTSProvider(api_key="test"),
            AzureSpeechTTSProvider(subscription_key="test"),
            MiniMaxStreamingProvider(api_key="test", group_id="grp"),
            FishAudioProvider(api_key="test"),
            GoogleCloudTTSBatchProvider(api_key="test"),
            LocalBatchTTSProvider(),
        ]
        required_fields = {
            "streaming_text_input",
            "streaming_audio_output",
            "cancel",
            "word_timestamps",
            "supported_audio_formats",
            "max_text_length",
        }
        gw = UnifiedTTSGateway()
        for p in providers:
            gw.register(p)
            cap_dict = p.capabilities.to_dict()
            self.assertTrue(required_fields.issubset(cap_dict.keys()))
            self.assertGreater(p.capabilities.max_text_length, 0)
            self.assertGreater(len(p.capabilities.supported_audio_formats), 0)

        # Verify tier classification
        self.assertEqual(gw.get_provider("elevenlabs").mode, ProviderMode.NATIVE_BIDIRECTIONAL)
        self.assertEqual(gw.get_provider("cartesia_sonic").mode, ProviderMode.NATIVE_BIDIRECTIONAL)
        self.assertEqual(gw.get_provider("volcengine_doubao").mode, ProviderMode.NATIVE_BIDIRECTIONAL)
        self.assertEqual(gw.get_provider("dashscope_cosyvoice").mode, ProviderMode.NATIVE_BIDIRECTIONAL)
        self.assertEqual(gw.get_provider("openai_tts").mode, ProviderMode.SEGMENTED_STREAMING)
        self.assertEqual(gw.get_provider("azure_speech").mode, ProviderMode.SEGMENTED_STREAMING)
        self.assertEqual(gw.get_provider("minimax_speech").mode, ProviderMode.SEGMENTED_STREAMING)
        self.assertEqual(gw.get_provider("fish_audio").mode, ProviderMode.SEGMENTED_STREAMING)
        self.assertEqual(gw.get_provider("google_cloud_tts").mode, ProviderMode.BATCH)
        self.assertEqual(gw.get_provider("local_batch_tts").mode, ProviderMode.BATCH)

        # Verify capability-based auto selection ranks lowest latency first
        selected = gw.select_providers_by_capability(
            audio_format=AudioFormat.PCM_24KHZ_16BIT,
            require_word_timestamps=True,
            require_cancel=True,
        )
        self.assertEqual(
            selected[:4],
            ["elevenlabs", "cartesia_sonic", "volcengine_doubao", "dashscope_cosyvoice"],
        )
        self.assertNotIn("azure_speech", selected)  # REST endpoint does not emit word timestamps
        self.assertNotIn("openai_tts", selected)  # word_timestamps=False
        self.assertNotIn("google_cloud_tts", selected)  # cancel=False

    # ------------------------------------------------------------------
    # 2. Smart Multilingual Text Segmenter
    # ------------------------------------------------------------------
    def test_02_streaming_text_segmenter(self) -> None:
        seg = StreamingTextSegmenter(
            max_text_length=30,
            config=SegmenterConfig(first_chunk_min_chars=6, min_chars=10, soft_max_chars=25, hard_max_chars=30),
        )
        deltas = [
            "你好，",
            "欢迎使用统一流式网关，",
            "圆周率约等于3.14。",
            "Dr. Smith tested latency in v2.0! ",
            "这是一段超过三十个字符并且没有任何标点符号的超长连续测试文本用来验证强制切分",
        ]
        outputs: list[str] = []
        for d in deltas:
            outputs.extend(seg.push(d))
        outputs.extend(seg.flush())

        # Ensure decimals and abbreviations were NOT broken
        joined = " ".join(outputs)
        self.assertIn("3.14", joined)
        self.assertIn("Dr. Smith", joined)
        # Ensure strict max_text_length compliance on every single segment
        for chunk in outputs:
            self.assertLessEqual(len(chunk), 30, f"Segment exceeded max_text_length: {chunk}")
        self.assertGreaterEqual(len(outputs), 4)

    # ------------------------------------------------------------------
    # 3. Native Bidirectional Streaming End-to-End
    # ------------------------------------------------------------------
    async def test_03_native_bidirectional_e2e(self) -> None:
        gw = UnifiedTTSGateway()
        gw.register(MockBidirectionalProvider("bidi", first_chunk_delay_s=0.005))

        cfg = TTSRequestConfig(
            voice="alloy",
            audio_format=AudioFormat.PCM_24KHZ_16BIT,
            enable_word_timestamps=True,
        )
        tokens = ["你好，", "这是", "原生", "双向流", "测试。"]
        frames = [f async for f in gw.stream(token_stream(tokens, delay_s=0.004), cfg, provider="bidi")]

        self.assertEqual(len(frames), len(tokens))
        self.assertEqual([f.sequence for f in frames], list(range(len(tokens))))
        self.assertTrue(all(f.mode == ProviderMode.NATIVE_BIDIRECTIONAL for f in frames))
        self.assertTrue(all(len(f.timestamps) == 1 for f in frames))
        self.assertEqual([f.timestamps[0].word for f in frames], tokens)

    # ------------------------------------------------------------------
    # 4. Segmented Streaming End-to-End (FIFO ordering across segments)
    # ------------------------------------------------------------------
    async def test_04_segmented_streaming_e2e(self) -> None:
        gw = UnifiedTTSGateway(GatewayConfig(max_prefetch_segments=2))
        seg_provider = MockSegmentedStreamingProvider("seg", chunk_delay_s=0.008, chunks_per_segment=3)
        gw.register(seg_provider)

        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT)
        tokens = ["第一句话，", "用于测试分段流式。", "第二句话在这里！", "第三句话收尾。"]
        frames = [f async for f in gw.stream(token_stream(tokens, delay_s=0.003), cfg, provider="seg")]

        self.assertGreaterEqual(len(seg_provider.received_segments), 2)
        self.assertEqual(len(frames), len(seg_provider.received_segments) * 3)
        # Strict FIFO ordering across segments and sequence numbers
        self.assertEqual([f.sequence for f in frames], list(range(len(frames))))
        seg_indices = [f.segment_index for f in frames]
        self.assertEqual(seg_indices, sorted(seg_indices))
        self.assertTrue(all(f.mode == ProviderMode.SEGMENTED_STREAMING for f in frames))

    # ------------------------------------------------------------------
    # 5. Batch Provider Fallback End-to-End (Uniform Streaming Frame Slicing)
    # ------------------------------------------------------------------
    async def test_05_batch_fallback_e2e(self) -> None:
        gw = UnifiedTTSGateway()
        batch_provider = MockBatchProvider("batch", synthesis_delay_s=0.01)
        gw.register(batch_provider)

        cfg = TTSRequestConfig(
            audio_format=AudioFormat.PCM_24KHZ_16BIT,
            chunk_size_bytes=1024,
            enable_word_timestamps=True,
        )
        tokens = ["普通批量模型，", "网关负责断句并切片流式吐出。", "这是第二段内容。"]
        frames = [f async for f in gw.stream(token_stream(tokens, delay_s=0.002), cfg, provider="batch")]

        self.assertGreaterEqual(len(batch_provider.received_segments), 2)
        # 3000 samples * 2 bytes = 6000 bytes per segment -> 6 frames per segment at 1024B chunk size
        self.assertEqual(len(frames), len(batch_provider.received_segments) * 6)
        self.assertTrue(all(len(f.data) <= 1024 for f in frames))
        self.assertTrue(all(f.mode == ProviderMode.BATCH for f in frames))
        # Timestamps attached to first frame of each segment
        ts_frames = [f for f in frames if f.timestamps]
        self.assertEqual(len(ts_frames), len(batch_provider.received_segments))

    # ------------------------------------------------------------------
    # 6. Barge-in Cancellation (Native cancel=True & Cooperative cancel=False)
    # ------------------------------------------------------------------
    async def test_06_cancellation_native_and_cooperative(self) -> None:
        gw = UnifiedTTSGateway()
        bidi = MockBidirectionalProvider("bidi", first_chunk_delay_s=0.02)
        batch = MockBatchProvider("batch", synthesis_delay_s=0.02)
        gw.register(bidi)
        gw.register(batch)

        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT, chunk_size_bytes=512)

        # Case A: Native bidirectional cancel
        received_bidi = []
        async with gw.create_session(cfg, provider="bidi") as session:
            for i in range(10):
                await session.push_text(f"片段{i} ")
            await session.end_input()
            async for frame in session:
                received_bidi.append(frame)
                if len(received_bidi) == 2:
                    await session.cancel()
                    break
        self.assertTrue(session.metrics.cancelled)
        self.assertIsNotNone(bidi.last_session)
        self.assertTrue(bidi.last_session.cancel_called)
        self.assertLess(len(received_bidi), 10)

        # Case B: Batch cooperative cancel (provider.capabilities.cancel == False)
        received_batch = []
        async with gw.create_session(cfg, provider="batch") as session2:
            await session2.push_text("第一段用于测试取消。")
            await session2.push_text("第二段不应再被完整播放。")
            await session2.end_input()
            async for frame in session2:
                received_batch.append(frame)
                if len(received_batch) == 2:
                    await session2.cancel()
                    break
        self.assertTrue(session2.metrics.cancelled)
        self.assertEqual(len(received_batch), 2)

    # ------------------------------------------------------------------
    # 7. Automatic Multi-Tier Failover (Bidirectional -> Segmented -> Batch)
    # ------------------------------------------------------------------
    async def test_07_multi_tier_automatic_fallback(self) -> None:
        gw = UnifiedTTSGateway()
        gw.register(MockBidirectionalProvider("primary_bidi", should_fail_handshake=True))
        gw.register(MockSegmentedStreamingProvider("secondary_seg", should_fail=True))
        gw.register(MockBatchProvider("tertiary_batch", synthesis_delay_s=0.01))

        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT, chunk_size_bytes=2048)
        async with gw.create_session(
            cfg,
            provider="primary_bidi",
            fallbacks=["secondary_seg", "tertiary_batch"],
        ) as session:
            await session.push_text("主通道失败后自动降级，")
            await session.push_text("最终由批量通道兜底输出音频。")
            await session.end_input()
            frames = [f async for f in session]

        self.assertGreater(len(frames), 0)
        self.assertEqual(session.metrics.provider_used, "tertiary_batch")
        self.assertEqual(session.metrics.mode_used, ProviderMode.BATCH)
        self.assertEqual(len(session.metrics.fallback_history), 2)
        self.assertEqual(session.metrics.fallback_history[0]["from_provider"], "primary_bidi")
        self.assertEqual(session.metrics.fallback_history[1]["from_provider"], "secondary_seg")

        # When all providers fail -> AllProvidersFailedError
        gw.register(MockBatchProvider("broken_batch", should_fail=True))
        with self.assertRaises(AllProvidersFailedError):
            async for _ in gw.stream(
                token_stream(["测试全链路失败。"]),
                cfg,
                provider="primary_bidi",
                fallbacks=["secondary_seg", "broken_batch"],
            ):
                pass

    # ------------------------------------------------------------------
    # 8. Capability Validation (Unsupported Format / Strict Timestamps)
    # ------------------------------------------------------------------
    async def test_08_capability_validation(self) -> None:
        gw = UnifiedTTSGateway(GatewayConfig(strict_word_timestamps=True))
        gw.register(MockSegmentedStreamingProvider("seg_no_ts"))

        # Unsupported format
        bad_fmt_cfg = TTSRequestConfig(audio_format=AudioFormat.MULAW_8KHZ)
        with self.assertRaises(AllProvidersFailedError) as ctx:
            async for _ in gw.stream(token_stream(["测试格式校验。"]), bad_fmt_cfg, provider="seg_no_ts"):
                pass
        self.assertIn("does not support audio format", str(ctx.exception))

        # Direct validate_config raises UnsupportedCapabilityError
        with self.assertRaises(UnsupportedCapabilityError):
            gw.get_provider("seg_no_ts").validate_config(
                TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT, enable_word_timestamps=True),
                strict_timestamps=True,
            )

    # ------------------------------------------------------------------
    # 9. Real Local HTTP & In-Memory WebSocket Vendor Protocol Tests
    # ------------------------------------------------------------------
    async def test_09_vendor_protocols_real_http_and_ws(self) -> None:
        # Part A: Real local HTTP server simulating OpenAI streaming & Google Cloud batch
        pcm_payload = synthesize_pcm_tone(1200, sample_rate=24000)

        class MockVendorHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path.startswith("/v1/audio/speech"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(pcm_payload)))
                    self.end_headers()
                    self.wfile.write(pcm_payload)
                elif self.path.startswith("/v1/text:synthesize"):
                    body = json.dumps(
                        {
                            "audioContent": base64.b64encode(pcm_payload).decode("ascii"),
                            "timepoints": [{"markName": "hello", "timeSeconds": 0.12}],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        server = HTTPServer(("127.0.0.1", 0), MockVendorHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            async with httpx.AsyncClient() as client:
                gw = UnifiedTTSGateway()
                gw.register(
                    OpenAITTSProvider(
                        api_key="sk-test",
                        base_url=f"http://127.0.0.1:{port}/v1",
                        client=client,
                    )
                )
                gw.register(
                    GoogleCloudTTSBatchProvider(
                        api_key="gcp-test",
                        endpoint=f"http://127.0.0.1:{port}/v1/text:synthesize",
                        client=client,
                    )
                )
                # Also test ElevenLabs & Cartesia via in-memory WS connector
                el_ws = _InMemoryWebSocket("elevenlabs")
                ct_ws = _InMemoryWebSocket("cartesia")

                async def el_connect(url, headers):
                    return el_ws

                async def ct_connect(url, headers):
                    return ct_ws

                gw.register(ElevenLabsBidirectionalProvider(api_key="el-test", ws_connector=el_connect))
                gw.register(CartesiaSonicProvider(api_key="ct-test", ws_connector=ct_connect))

                cfg = TTSRequestConfig(
                    voice="alloy",
                    audio_format=AudioFormat.PCM_24KHZ_16BIT,
                    enable_word_timestamps=True,
                    chunk_size_bytes=800,
                )

                # 1) OpenAI real HTTP streaming
                oa_frames = [
                    f async for f in gw.stream(token_stream(["OpenAI 流式测试。"]), cfg, provider="openai_tts")
                ]
                self.assertEqual(sum(len(f.data) for f in oa_frames), len(pcm_payload))

                # 2) Google Cloud TTS real HTTP batch
                gcp_frames = [
                    f
                    async for f in gw.stream(
                        token_stream(["Google Cloud 批量测试。"]), cfg, provider="google_cloud_tts"
                    )
                ]
                self.assertEqual(sum(len(f.data) for f in gcp_frames), len(pcm_payload))
                self.assertEqual(gcp_frames[0].timestamps[0].word, "hello")

                # 3) ElevenLabs WebSocket duplex
                el_frames = [
                    f
                    async for f in gw.stream(
                        token_stream(["Hello ", "world!"]), cfg, provider="elevenlabs"
                    )
                ]
                self.assertEqual(len(el_frames), 2)
                self.assertGreater(len(el_frames[0].timestamps), 0)

                # 4) Cartesia Sonic WebSocket duplex
                ct_frames = [
                    f
                    async for f in gw.stream(
                        token_stream(["Fast ", "voice!"]), cfg, provider="cartesia_sonic"
                    )
                ]
                self.assertGreaterEqual(len(ct_frames), 2)
        finally:
            server.shutdown()
            server.server_close()

    # ------------------------------------------------------------------
    # 10. TTFA Latency Benchmark Across All 3 Tiers
    # ------------------------------------------------------------------
    async def test_10_ttfa_latency_ordering_across_three_tiers(self) -> None:
        gw = UnifiedTTSGateway()
        gw.register(MockBidirectionalProvider("tier1_bidi", first_chunk_delay_s=0.008))
        gw.register(MockSegmentedStreamingProvider("tier2_seg", chunk_delay_s=0.015, chunks_per_segment=3))
        gw.register(MockBatchProvider("tier3_batch", synthesis_delay_s=0.055))

        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT, chunk_size_bytes=1024)
        tokens = ["今天", "天气", "非常", "不错，", "我们", "去公园", "散步吧。"]

        ttfa_results: dict[str, float] = {}
        for name in ("tier1_bidi", "tier2_seg", "tier3_batch"):
            async with gw.create_session(cfg, provider=name) as session:
                async def feed():
                    async for tok in token_stream(tokens, delay_s=0.006):
                        await session.push_text(tok)
                    await session.end_input()

                feed_task = asyncio.create_task(feed())
                frames = [f async for f in session]
                await feed_task
                self.assertGreater(len(frames), 0)
                assert session.metrics.ttfa_ms is not None
                ttfa_results[name] = session.metrics.ttfa_ms

        print(
            f"\n[Benchmark TTFA] Native Bidirectional: {ttfa_results['tier1_bidi']:.1f}ms | "
            f"Segmented Streaming: {ttfa_results['tier2_seg']:.1f}ms | "
            f"Batch Fallback: {ttfa_results['tier3_batch']:.1f}ms"
        )
        self.assertLess(ttfa_results["tier1_bidi"], ttfa_results["tier2_seg"])
        self.assertLess(ttfa_results["tier2_seg"], ttfa_results["tier3_batch"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
