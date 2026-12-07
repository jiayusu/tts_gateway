"""Production hardening tests covering P0 (streaming, concurrency, pooling),
P1 (v3 registry, security, vendor protocols, OSS runtimes), and P2 (circuit breaker, Prometheus).
"""

from __future__ import annotations

import asyncio
import json
import struct
import unittest

import httpx
import numpy as np
import websockets

from tts_gateway import (
    AudioFormat,
    AudioTranscoder,
    CircuitBreakerPolicy,
    GatewayConfig,
    OpenAICompatibleTTSServer,
    PrometheusMetricsObserver,
    ProviderMode,
    TTSRequestConfig,
    UnifiedTTSGateway,
    build_wav_header,
    strip_wav_header,
)
from tts_gateway.adapters.runtime_adapters import float_audio_to_canonical_bytes
from tts_gateway.providers import (
    AzureSpeechTTSProvider,
    DashScopeCosyVoiceProvider,
    OpenAITTSProvider,
    VolcengineBidirectionalProvider,
)
from tts_gateway.providers.bidirectional import (
    VOLC_EVENT_FINISH_SESSION,
    VOLC_EVENT_SESSION_FINISHED,
    VOLC_EVENT_TASK_REQUEST,
    VOLC_EVENT_TTS_RESPONSE,
    decode_volcengine_frame,
    encode_volcengine_frame,
)
from tts_gateway.testing import (
    MockBidirectionalProvider,
    MockSegmentedStreamingProvider,
    synthesize_pcm_tone,
)


async def _async_chunks(items: list[bytes]):
    for it in items:
        yield it


async def _tokens(items: list[str]):
    for it in items:
        yield it


class TestProductionHardening(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # P0-1: Streaming FFmpeg Transcoder & Multi-Segment WAV Header Stripping
    # ------------------------------------------------------------------
    async def test_01_streaming_transcoder_and_wav_stripping(self) -> None:
        transcoder = AudioTranscoder()
        self.assertTrue(transcoder.available)

        pcm_part = synthesize_pcm_tone(2400, sample_rate=24000)  # 100ms
        # 1) PCM -> MP3 via true streaming FFmpeg pipe
        mp3_chunks = [
            c
            async for c in transcoder.transcode_stream(
                _async_chunks([pcm_part, pcm_part]),
                AudioFormat.PCM_24KHZ_16BIT,
                AudioFormat.MP3_128KBPS,
                chunk_size=1024,
            )
        ]
        mp3_total = b"".join(mp3_chunks)
        self.assertGreater(len(mp3_total), 200)
        self.assertTrue(mp3_total.startswith(b"ID3") or mp3_total[:2] in (b"\xff\xfb", b"\xff\xf3"))

        # 2) Multi-segment WAV passthrough strips duplicate RIFF headers
        wav1 = build_wav_header(24000, data_size=len(pcm_part)) + pcm_part
        wav2 = build_wav_header(24000, data_size=len(pcm_part)) + pcm_part
        self.assertEqual(strip_wav_header(wav2), pcm_part)
        stitched = b"".join(
            [
                c
                async for c in transcoder.transcode_stream(
                    _async_chunks([wav1, wav2]),
                    AudioFormat.WAV_24KHZ,
                    AudioFormat.WAV_24KHZ,
                )
            ]
        )
        self.assertTrue(stitched.startswith(b"RIFF"))
        self.assertEqual(len(stitched), 44 + len(pcm_part) * 2)

    # ------------------------------------------------------------------
    # P0-2: Full-Duplex WebSocket Server, Auth, DoS Guard, Rate Limit & v3 Registry
    # ------------------------------------------------------------------
    async def test_02_asgi_streaming_ws_security_and_registry(self) -> None:
        observer = PrometheusMetricsObserver()
        breaker = CircuitBreakerPolicy(failure_threshold=2, recovery_timeout_s=10.0)
        gw = UnifiedTTSGateway(resilience=breaker, metrics_observer=observer)
        gw.register(MockBidirectionalProvider("bidi_ok", first_chunk_delay_s=0.002))

        server = OpenAICompatibleTTSServer(
            gw,
            default_provider="bidi_ok",
            api_keys={"secret-key"},
            max_body_bytes=4096,
        )
        server.start()
        try:
            async with httpx.AsyncClient() as client:
                # Health & readiness
                self.assertEqual((await client.get(f"{server.base_url}/healthz")).status_code, 200)
                ready = await client.get(f"{server.base_url}/readyz")
                self.assertEqual(ready.status_code, 200)
                self.assertIn("bidi_ok", ready.json()["registered_providers"])

                # v3 registry query endpoint
                reg_resp = await client.get(
                    f"{server.base_url}/v1/tts/registry",
                    params={"adapter_family": "openai_compat"},
                )
                self.assertEqual(reg_resp.status_code, 200)
                self.assertGreaterEqual(reg_resp.json()["matched_count"], 15)

                # Auth guard -> 401
                unauth = await client.post(
                    f"{server.base_url}/v1/audio/speech",
                    json={"input": "hello", "response_format": "pcm"},
                )
                self.assertEqual(unauth.status_code, 401)

                # Body DoS guard -> 413
                too_big = await client.post(
                    f"{server.base_url}/v1/audio/speech",
                    headers={"Authorization": "Bearer secret-key"},
                    json={"input": "A" * 5000, "response_format": "pcm"},
                )
                self.assertEqual(too_big.status_code, 413)

                # Unknown provider -> 404 (no longer 500 crash)
                not_found = await client.post(
                    f"{server.base_url}/v1/audio/speech",
                    headers={"Authorization": "Bearer secret-key"},
                    json={"input": "hi", "extra_body": {"provider": "nonexistent"}},
                )
                self.assertEqual(not_found.status_code, 404)

                # True chunked streaming HTTP response (OGG_OPUS triggers live FFmpeg stream transcode)
                async with client.stream(
                    "POST",
                    f"{server.base_url}/v1/audio/speech",
                    headers={"Authorization": "Bearer secret-key"},
                    json={"input": "流式输出测试。", "response_format": "ogg_opus"},
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.headers.get("x-tts-streaming"), "true")
                    self.assertEqual(resp.headers.get("x-tts-transcoded"), "true")
                    body = await resp.aread()
                    self.assertTrue(body.startswith(b"OggS"))

            # Full-duplex WebSocket endpoint (/v1/audio/speech/ws)
            async with websockets.connect(
                server.ws_url,
                additional_headers={"Authorization": "Bearer secret-key"},
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "start",
                            "provider": "bidi_ok",
                            "response_format": "pcm",
                            "enable_word_timestamps": True,
                        }
                    )
                )
                started = json.loads(await ws.recv())
                self.assertEqual(started["type"], "started")

                await ws.send(json.dumps({"type": "text", "delta": "你好，"}))
                await ws.send(json.dumps({"type": "text", "delta": "全双工流式网关！"}))
                await ws.send(json.dumps({"type": "end"}))

                audio_chunks: list[bytes] = []
                done_msg = None
                while True:
                    msg = await ws.recv()
                    if isinstance(msg, bytes):
                        audio_chunks.append(msg)
                    else:
                        parsed = json.loads(msg)
                        if parsed["type"] == "done":
                            done_msg = parsed
                            break
                self.assertGreater(len(audio_chunks), 0)
                self.assertIsNotNone(done_msg)
                self.assertEqual(done_msg["metrics"]["provider_used"], "bidi_ok")

            # Prometheus /metrics endpoint reflects recorded sessions
            async with httpx.AsyncClient() as client:
                metrics_resp = await client.get(f"{server.base_url}/metrics")
                self.assertEqual(metrics_resp.status_code, 200)
                self.assertIn("tts_gateway_sessions_total", metrics_resp.text)
                self.assertIn("tts_gateway_ttfa_ms", metrics_resp.text)
        finally:
            server.stop()

    # ------------------------------------------------------------------
    # P0-3: HTTP Connection Pool Reuse + Clean Teardown & Programming Bug Fail-Fast
    # ------------------------------------------------------------------
    async def test_03_http_pool_reuse_and_fail_fast_bugs(self) -> None:
        provider = OpenAITTSProvider(api_key="sk-test")
        c1 = provider._get_http_client()
        c2 = provider._get_http_client()
        self.assertIs(c1, c2)
        await provider.aclose()
        self.assertTrue(c1.is_closed)

        # Programming bug (TypeError) must surface directly, NOT trigger silent fallback
        class BuggyProvider(MockSegmentedStreamingProvider):
            async def synthesize_stream(self, text, config, cancel_event):
                raise TypeError("simulated bug in adapter")
                yield  # pragma: no cover

        gw = UnifiedTTSGateway()
        gw.register(BuggyProvider("buggy"))
        gw.register(MockBidirectionalProvider("healthy_fallback"))
        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT)
        with self.assertRaises(TypeError):
            async for _ in gw.stream(_tokens(["hello."]), cfg, provider="buggy", fallbacks=["healthy_fallback"]):
                pass

    # ------------------------------------------------------------------
    # P1: Volcengine Binary Framing, DashScope Handshake+Timestamps, Azure SSML Escaping, OSS PCM16
    # ------------------------------------------------------------------
    async def test_04_vendor_protocols_ssml_and_oss_pcm16(self) -> None:
        # 1) Azure SSML XML injection escaping
        ssml = AzureSpeechTTSProvider.build_ssml(
            'Hello <break time="10s"/> & friends',
            language='zh-CN" onclick="bad',
            voice='zh-CN-Xiaoxiao"><voice name="evil',
            speed=1.2,
        )
        self.assertNotIn('<break time="10s"/>', ssml)
        self.assertIn("&lt;break", ssml)
        self.assertIn("&quot;", ssml)

        # 2) Volcengine v3 binary frame round-trip
        pcm_sample = synthesize_pcm_tone(480, sample_rate=24000)
        client_frame = encode_volcengine_frame(
            VOLC_EVENT_TASK_REQUEST, {"req_params": {"text": "你好"}}, session_id="sid-1"
        )
        decoded_req = decode_volcengine_frame(client_frame)
        self.assertEqual(decoded_req["event"], VOLC_EVENT_TASK_REQUEST)
        self.assertEqual(decoded_req["session_id"], "sid-1")
        self.assertEqual(decoded_req["payload"]["req_params"]["text"], "你好")

        # Build a server audio-only binary frame (msg_type=0xB, with_event=0x4)
        def _make_volc_audio_frame(sid: str, audio: bytes) -> bytes:
            sid_b = sid.encode("utf-8")
            return (
                bytes((0x11, 0xB4, 0x00, 0x00))
                + struct.pack(">I", VOLC_EVENT_TTS_RESPONSE)
                + struct.pack(">I", len(sid_b))
                + sid_b
                + struct.pack(">I", len(audio))
                + audio
            )

        def _make_volc_finish_frame(sid: str) -> bytes:
            sid_b = sid.encode("utf-8")
            payload = b"{}"
            return (
                bytes((0x11, 0x94, 0x10, 0x00))
                + struct.pack(">I", VOLC_EVENT_SESSION_FINISHED)
                + struct.pack(">I", len(sid_b))
                + sid_b
                + struct.pack(">I", len(payload))
                + payload
            )

        class _MockVolcBinaryWS:
            def __init__(self):
                self.q: asyncio.Queue[bytes] = asyncio.Queue()

            async def send(self, data):
                assert isinstance(data, bytes)
                frame = decode_volcengine_frame(data)
                if frame["event"] == 1:  # VOLC_EVENT_START_CONNECTION
                    await self.q.put(
                        bytes((0x11, 0x94, 0x10, 0x00))
                        + struct.pack(">I", 50)  # VOLC_EVENT_CONNECTION_STARTED
                        + struct.pack(">I", 2)
                        + b"{}"
                    )
                elif frame["event"] == VOLC_EVENT_TASK_REQUEST:
                    await self.q.put(_make_volc_audio_frame(frame["session_id"], pcm_sample))
                elif frame["event"] == VOLC_EVENT_FINISH_SESSION:
                    await self.q.put(_make_volc_finish_frame(frame["session_id"]))

            async def recv(self):
                return await self.q.get()

            async def close(self):
                pass

        volc_ws = _MockVolcBinaryWS()
        async def _volc_conn(url, headers):
            return volc_ws

        gw = UnifiedTTSGateway()
        gw.register(VolcengineBidirectionalProvider("app", "tok", ws_connector=_volc_conn))
        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT, enable_word_timestamps=True)
        v_frames = [f async for f in gw.stream(_tokens(["测试"]), cfg, provider="volcengine_doubao")]
        self.assertEqual(len(v_frames), 1)
        self.assertEqual(v_frames[0].data, pcm_sample)

        # 3) DashScope `task-started` handshake + `result-generated` word timestamps
        class _MockDashScopeWS:
            def __init__(self):
                self.q: asyncio.Queue[str | bytes] = asyncio.Queue()

            async def send(self, data):
                msg = json.loads(data)
                action = msg["header"]["action"]
                if action == "run-task":
                    await self.q.put(json.dumps({"header": {"event": "task-started"}}))
                elif action == "continue-task":
                    await self.q.put(pcm_sample)
                    await self.q.put(
                        json.dumps(
                            {
                                "header": {"event": "result-generated"},
                                "payload": {
                                    "output": {
                                        "sentence": {
                                            "words": [{"text": "阿里", "begin_time": 0, "end_time": 120}]
                                        }
                                    }
                                },
                            }
                        )
                    )
                elif action == "finish-task":
                    await self.q.put(json.dumps({"header": {"event": "task-finished"}}))

            async def recv(self):
                return await self.q.get()

            async def close(self):
                pass

        ds_ws = _MockDashScopeWS()
        async def _ds_conn(url, headers):
            return ds_ws

        gw.register(DashScopeCosyVoiceProvider("sk-ds", ws_connector=_ds_conn))
        ds_frames = [f async for f in gw.stream(_tokens(["阿里"]), cfg, provider="dashscope_cosyvoice")]
        self.assertEqual(sum(len(f.data) for f in ds_frames), len(pcm_sample))
        ts_words = [t.word for f in ds_frames for t in f.timestamps]
        self.assertEqual(ts_words, ["阿里"])

        # 4) Local OSS float32 -> canonical s16le PCM / WAV resampling
        float_wave = np.sin(np.linspace(0, 6.28, 1600, dtype=np.float32))  # 100ms @ 16kHz
        pcm_24k = float_audio_to_canonical_bytes(float_wave, 16000, AudioFormat.PCM_24KHZ_16BIT)
        self.assertEqual(len(pcm_24k), 2400 * 2)  # resampled 16k -> 24k, 16-bit
        wav_24k = float_audio_to_canonical_bytes(float_wave, 16000, AudioFormat.WAV_24KHZ)
        self.assertTrue(wav_24k.startswith(b"RIFF"))

    # ------------------------------------------------------------------
    # P2: Circuit Breaker Opens After Threshold & Fails Fast to Fallback
    # ------------------------------------------------------------------
    async def test_05_circuit_breaker_fast_failover(self) -> None:
        breaker = CircuitBreakerPolicy(failure_threshold=2, recovery_timeout_s=60.0)
        gw = UnifiedTTSGateway(GatewayConfig(), resilience=breaker)

        class CountingFailingProvider(MockSegmentedStreamingProvider):
            def __init__(self, name: str):
                super().__init__(name, should_fail=True)
                self.attempts = 0

            async def synthesize_stream(self, text, config, cancel_event):
                self.attempts += 1
                async for f in super().synthesize_stream(text, config, cancel_event):
                    yield f

        failing = CountingFailingProvider("flaky_primary")
        healthy = MockBidirectionalProvider("healthy_backup", first_chunk_delay_s=0.001)
        gw.register(failing)
        gw.register(healthy)

        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT)

        # First 2 calls trip the circuit breaker
        for _ in range(2):
            frames = [f async for f in gw.stream(_tokens(["测试熔断。"]), cfg, provider="flaky_primary", fallbacks=["healthy_backup"])]
            self.assertGreater(len(frames), 0)
        self.assertEqual(breaker.get_state_name("flaky_primary"), "open")
        self.assertEqual(failing.attempts, 2)

        # 3rd call must short-circuit without invoking flaky_primary at all!
        async with gw.create_session(cfg, provider="flaky_primary", fallbacks=["healthy_backup"]) as sess:
            await sess.push_text("熔断后直接跳过主通道。")
            await sess.end_input()
            frames = [f async for f in sess]
        self.assertGreater(len(frames), 0)
        self.assertEqual(failing.attempts, 2)  # NOT called a 3rd time
        self.assertIn("Circuit breaker OPEN", sess.metrics.fallback_history[0]["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
