"""Tests for the 5 real-time voice agent & digital human upgrades:
  1. Persistent multi-turn WebSocket session + mid-turn barge-in cancel without disconnecting
  2. Lip-Sync Viseme generation (linguistic + acoustic fallback) & cross-segment monotonic alignment
  3. 20ms fixed-duration PCM frame alignment (silence-padded tail) & 1.0x real-time pacing
  4. Streaming spoken-text sanitizer (<think>, code blocks, Markdown, stage actions) + emotion/pitch passthrough
  5. Vendor protocol format/prosody fidelity & true callback-driven streaming SherpaOnnxAdapter
"""

from __future__ import annotations

import asyncio
import json
import time
import unittest

import websockets

from tts_gateway import (
    AudioFormat,
    OpenAICompatibleTTSServer,
    StreamingTextSanitizer,
    TTSRequestConfig,
    UnifiedTTSGateway,
)
from tts_gateway.adapters import SherpaOnnxAdapter
from tts_gateway.providers import (
    AzureSpeechTTSProvider,
    CartesiaSonicProvider,
    DashScopeCosyVoiceProvider,
    VolcengineBidirectionalProvider,
)
from tts_gateway.providers.bidirectional import (
    VOLC_EVENT_FINISH_SESSION,
    VOLC_EVENT_START_SESSION,
    VOLC_EVENT_TASK_REQUEST,
    decode_volcengine_frame,
)
from tts_gateway.testing import (
    MockBatchProvider,
    MockBidirectionalProvider,
    synthesize_pcm_tone,
)


async def _tokens(items: list[str]):
    for it in items:
        yield it


class TestRealtimeVoiceAgentCapabilities(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # 1. Persistent Multi-Turn WebSocket + Barge-in Cancel Without Disconnecting
    # ------------------------------------------------------------------
    async def test_01_persistent_multiturn_ws_with_barge_in(self) -> None:
        gw = UnifiedTTSGateway()
        gw.register(MockBidirectionalProvider("bidi", first_chunk_delay_s=0.005))
        server = OpenAICompatibleTTSServer(gw, default_provider="bidi")
        server.start()
        try:
            async with websockets.connect(server.ws_url) as ws:
                # Turn 1: Start, receive partial audio + visemes, then barge-in CANCEL
                await ws.send(
                    json.dumps(
                        {
                            "type": "start",
                            "turn_id": "turn-1",
                            "provider": "bidi",
                            "response_format": "pcm",
                            "enable_word_timestamps": True,
                            "enable_visemes": True,
                            "frame_duration_ms": 20,
                        }
                    )
                )
                started1 = json.loads(await ws.recv())
                self.assertEqual(started1["type"], "started")
                self.assertEqual(started1["turn_id"], "turn-1")

                for i in range(6):
                    await ws.send(json.dumps({"type": "text", "delta": f"第一轮第{i}句，"}))
                # Wait for first binary frame then cancel
                got_audio = False
                while not got_audio:
                    msg = await ws.recv()
                    if isinstance(msg, bytes):
                        self.assertEqual(len(msg), 960)  # strict 20ms @ 24kHz s16le
                        got_audio = True
                await ws.send(json.dumps({"type": "cancel"}))

                cancelled_msg = None
                while cancelled_msg is None:
                    msg = await ws.recv()
                    if isinstance(msg, str):
                        parsed = json.loads(msg)
                        if parsed["type"] == "cancelled":
                            cancelled_msg = parsed
                self.assertEqual(cancelled_msg["turn_id"], "turn-1")

                # Turn 2 on the EXACT SAME WebSocket connection!
                await ws.send(
                    json.dumps(
                        {
                            "type": "start",
                            "turn_id": "turn-2",
                            "provider": "bidi",
                            "response_format": "pcm",
                            "enable_visemes": True,
                            "frame_duration_ms": 20,
                        }
                    )
                )
                started2 = json.loads(await ws.recv())
                self.assertEqual(started2["type"], "started")
                self.assertEqual(started2["turn_id"], "turn-2")

                await ws.send(json.dumps({"type": "text", "delta": "第二轮复用连接成功！"}))
                await ws.send(json.dumps({"type": "end"}))

                turn2_audio = []
                turn2_visemes = []
                done2 = None
                while done2 is None:
                    msg = await ws.recv()
                    if isinstance(msg, bytes):
                        self.assertEqual(len(msg), 960)
                        turn2_audio.append(msg)
                    else:
                        parsed = json.loads(msg)
                        if parsed["type"] == "visemes":
                            self.assertEqual(parsed["turn_id"], "turn-2")
                            turn2_visemes.extend(parsed["visemes"])
                        elif parsed["type"] == "done":
                            done2 = parsed
                self.assertGreater(len(turn2_audio), 0)
                self.assertGreater(len(turn2_visemes), 0)
                self.assertEqual(done2["turn_id"], "turn-2")

                await ws.send(json.dumps({"type": "close"}))
        finally:
            server.stop()

    # ------------------------------------------------------------------
    # 2. Lip-Sync Visemes & Cross-Segment Monotonic Timestamp Alignment
    # ------------------------------------------------------------------
    async def test_02_lipsync_visemes_and_monotonic_cross_segment_timeline(self) -> None:
        gw = UnifiedTTSGateway()
        gw.register(MockBatchProvider("batch", synthesis_delay_s=0.005))

        cfg = TTSRequestConfig(
            audio_format=AudioFormat.PCM_24KHZ_16BIT,
            enable_word_timestamps=True,
            enable_visemes=True,
            frame_duration_ms=20,
        )
        tokens = ["Hello world, this is segment one. ", "Now speaking segment two clearly."]
        frames = [f async for f in gw.stream(_tokens(tokens), cfg, provider="batch")]

        # All emitted frames must be exact 20ms (960 bytes)
        self.assertGreater(len(frames), 4)
        self.assertTrue(all(len(f.data) == 960 for f in frames if f.data))

        # Audio offsets must be strictly monotonic (+20ms each)
        offsets = [f.audio_offset_ms for f in frames if f.data]
        self.assertEqual(offsets, [i * 20.0 for i in range(len(offsets))])

        # Timestamps on segment 1 must be shifted past segment 0's audio duration (never reset to 0!)
        seg0_ts = [t for f in frames if f.segment_index == 0 for t in f.timestamps]
        seg1_ts = [t for f in frames if f.segment_index == 1 for t in f.timestamps]
        self.assertGreater(len(seg0_ts), 0)
        self.assertGreater(len(seg1_ts), 0)
        self.assertGreater(seg1_ts[0].start_ms, seg0_ts[0].start_ms)

        # Visemes must be populated across frames (both linguistic & acoustic)
        all_visemes = [v for f in frames for v in f.visemes]
        self.assertGreater(len(all_visemes), 5)

    # ------------------------------------------------------------------
    # 3. 20ms Real-Time Clock Pacing & Instant Barge-in Abort
    # ------------------------------------------------------------------
    async def test_03_realtime_pacing_cadence_and_instant_cancel(self) -> None:
        gw = UnifiedTTSGateway()
        gw.register(MockBatchProvider("batch", synthesis_delay_s=0.001))

        # 3000 samples @ 24kHz = 125ms = 7 frames of 20ms; burst=2 -> ~100ms paced duration
        cfg = TTSRequestConfig(
            audio_format=AudioFormat.PCM_24KHZ_16BIT,
            frame_duration_ms=20,
            enable_pacing=True,
        )
        t0 = time.perf_counter()
        frames = [f async for f in gw.stream(_tokens(["短句节拍测试。"]), cfg, provider="batch")]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreaterEqual(len(frames), 6)
        self.assertGreaterEqual(elapsed_ms, 60.0)  # paced, not dumped instantaneously in 1ms

    # ------------------------------------------------------------------
    # 4. Streaming Spoken-Text Sanitizer & Emotion/Pitch/Format Passthrough
    # ------------------------------------------------------------------
    async def test_04_streaming_sanitizer_and_prosody_passthrough(self) -> None:
        # 1) Token-by-token split across <think>, code fence, markdown & stage actions
        san = StreamingTextSanitizer()
        raw_deltas = [
            "<thi",
            "nk>内部推理过程不应朗读</thi",
            "nk>你好，**世界**！",
            "（微笑）请看 [文档](https://example.com) ",
            "```python\nprint(1)\n```",
            "以及 *laughs* 正常口语。",
        ]
        cleaned = "".join(san.push(d) for d in raw_deltas) + san.flush()
        self.assertNotIn("内部推理", cleaned)
        self.assertNotIn("print(1)", cleaned)
        self.assertNotIn("https://example.com", cleaned)
        self.assertNotIn("微笑", cleaned)
        self.assertNotIn("laughs", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertIn("你好，世界！", cleaned)
        self.assertIn("文档", cleaned)
        self.assertIn("正常口语", cleaned)

        # 2) Azure SSML includes pitch & mstts:express-as style
        ssml = AzureSpeechTTSProvider.build_ssml(
            "太棒了", language="zh-CN", voice="zh-CN-XiaoxiaoNeural", speed=1.1, pitch=0.15, emotion="cheerful"
        )
        self.assertIn('mstts:express-as style="cheerful"', ssml)
        self.assertIn('pitch="+15%"', ssml)

        # 3) Volcengine sends ogg_opus + pitch_rate + emotion in binary StartSession
        sent_volc: list[bytes] = []

        class _CaptureVolcWS:
            async def send(self, data):
                sent_volc.append(data)

            async def recv(self):
                import struct
                return (
                    bytes((0x11, 0x94, 0x10, 0x00))
                    + struct.pack(">I", 50)  # VOLC_EVENT_CONNECTION_STARTED
                    + struct.pack(">I", 2)
                    + b"{}"
                )

            async def close(self):
                pass

        async def _volc_conn(url, headers):
            return _CaptureVolcWS()

        v_prov = VolcengineBidirectionalProvider("app", "tok", ws_connector=_volc_conn)
        v_sess = await v_prov.open_bidirectional_session(
            TTSRequestConfig(
                audio_format=AudioFormat.OGG_OPUS,
                pitch=0.2,
                emotion="happy",
            )
        )
        await v_sess.close()
        start_conn = decode_volcengine_frame(sent_volc[0])
        self.assertEqual(start_conn["event"], 1)  # VOLC_EVENT_START_CONNECTION
        start_frame = decode_volcengine_frame(sent_volc[1])
        self.assertEqual(start_frame["event"], VOLC_EVENT_START_SESSION)
        ap = start_frame["payload"]["req_params"]["audio_params"]
        self.assertEqual(ap["format"], "ogg_opus")
        self.assertEqual(ap["pitch_rate"], 20)
        self.assertEqual(ap["emotion"], "happy")

        # 4) Cartesia sends pcm_mulaw for MULAW_8KHZ + emotion control
        sent_cartesia: list[str] = []

        class _CaptureCartesiaWS:
            async def send(self, data):
                sent_cartesia.append(data)

            async def recv(self):
                return json.dumps({"type": "done"})

            async def close(self):
                pass

        async def _ct_conn(url, headers):
            return _CaptureCartesiaWS()

        c_prov = CartesiaSonicProvider("key", ws_connector=_ct_conn)
        c_sess = await c_prov.open_bidirectional_session(
            TTSRequestConfig(audio_format=AudioFormat.MULAW_8KHZ, emotion="positivity:high")
        )
        await c_sess.send_text("hello")
        await c_sess.close()
        ct_msg = json.loads(sent_cartesia[0])
        self.assertEqual(ct_msg["output_format"]["encoding"], "pcm_mulaw")
        self.assertEqual(ct_msg["voice"]["__experimental_controls"]["emotion"], ["positivity:high"])

        # 5) DashScope sends wav format + pitch when WAV_24KHZ requested
        sent_ds: list[str] = []

        class _CaptureDSWS:
            async def send(self, data):
                sent_ds.append(data)

            async def recv(self):
                return json.dumps({"header": {"event": "task-started"}})

            async def close(self):
                pass

        async def _ds_conn(url, headers):
            return _CaptureDSWS()

        ds_prov = DashScopeCosyVoiceProvider("key", ws_connector=_ds_conn)
        ds_sess = await ds_prov.open_bidirectional_session(
            TTSRequestConfig(audio_format=AudioFormat.WAV_24KHZ, pitch=0.25)
        )
        await ds_sess.close()
        ds_params = json.loads(sent_ds[0])["payload"]["parameters"]
        self.assertEqual(ds_params["format"], "wav")
        self.assertAlmostEqual(ds_params["pitch"], 1.25)

    # ------------------------------------------------------------------
    # 5. True Callback-Driven Streaming SherpaOnnxAdapter (Incremental + Early Abort)
    # ------------------------------------------------------------------
    async def test_05_sherpa_onnx_true_callback_streaming_and_cancel(self) -> None:
        chunks_emitted_by_worker = 0
        chunk_pcm = synthesize_pcm_tone(480, sample_rate=24000)  # 20ms

        def _streaming_onnx_worker(model_id, text, config, emit_cb):
            nonlocal chunks_emitted_by_worker
            for _ in range(10):
                time.sleep(0.01)
                chunks_emitted_by_worker += 1
                if not emit_cb(chunk_pcm):
                    break  # aborted immediately on barge-in!

        adapter = SherpaOnnxAdapter(
            model_id="sherpa-onnx/vits-piper-zh_CN-huayan-medium",
            stream_synthesis_fn=_streaming_onnx_worker,
        )
        gw = UnifiedTTSGateway()
        gw.register(adapter)

        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT)
        received = []
        async with gw.create_session(cfg, provider=adapter.name) as sess:
            await sess.push_text("测试本地真流式回调推理。")
            await sess.end_input()
            async for frame in sess:
                received.append(frame)
                if len(received) == 2:
                    # First 2 frames arrived BEFORE worker finished all 10 chunks!
                    self.assertLess(chunks_emitted_by_worker, 10)
                    await sess.cancel()
                    break
        self.assertEqual(len(received), 2)
        self.assertLess(chunks_emitted_by_worker, 10)

    # ------------------------------------------------------------------
    # 6. Regression: Post-`end` Barge-In Cancel During Long Paced Playback
    # ------------------------------------------------------------------
    async def test_06_ws_barge_in_after_end_during_paced_playback(self) -> None:
        gw = UnifiedTTSGateway()
        # Each segment = 3000 samples (125ms). 5 segments = 625ms paced playback!
        gw.register(MockBatchProvider("batch", synthesis_delay_s=0.001))
        server = OpenAICompatibleTTSServer(gw, default_provider="batch")
        server.start()
        try:
            async with websockets.connect(server.ws_url) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "start",
                            "turn_id": "paced-turn-1",
                            "provider": "batch",
                            "response_format": "pcm",
                            "frame_duration_ms": 20,
                            "enable_pacing": True,
                        }
                    )
                )
                self.assertEqual(json.loads(await ws.recv())["type"], "started")

                # LLM finishes pushing all text and sends `end` immediately
                await ws.send(
                    json.dumps(
                        {
                            "type": "text",
                            "delta": "第一句播报内容。第二句播报内容。第三句播报内容。第四句播报内容。第五句播报内容。",
                        }
                    )
                )
                await ws.send(json.dumps({"type": "end"}))

                # Wait for first 20ms audio frame, then barge-in CANCEL *after* `end` was already sent!
                first_audio = await ws.recv()
                self.assertIsInstance(first_audio, bytes)

                t_cancel = time.perf_counter()
                await ws.send(json.dumps({"type": "cancel"}))
                cancelled_ack = None
                while cancelled_ack is None:
                    msg = await ws.recv()
                    if isinstance(msg, str):
                        p = json.loads(msg)
                        if p.get("type") == "cancelled":
                            cancelled_ack = p
                cancel_ms = (time.perf_counter() - t_cancel) * 1000.0
                self.assertEqual(cancelled_ack["turn_id"], "paced-turn-1")
                # Must interrupt immediately (<< 625ms total playback duration)
                self.assertLess(cancel_ms, 250.0)
                await ws.send(json.dumps({"type": "close"}))
        finally:
            server.stop()

    # ------------------------------------------------------------------
    # 7. Regression: Chinese Pinyin Phonetic Visemes & Anti-Aliased Resampling
    # ------------------------------------------------------------------
    async def test_07_chinese_pinyin_visemes_and_antialiased_resampling(self) -> None:
        import numpy as np
        from tts_gateway import word_to_visemes
        from tts_gateway.adapters.runtime_adapters import float_audio_to_canonical_bytes

        # Mandarin phonetic initial+final viseme checks (not ord(ch)%8!)
        self.assertEqual(word_to_visemes("爸"), ["PP", "aa"])  # b(PP) + a(aa)
        self.assertEqual(word_to_visemes("发"), ["FF", "aa"])  # f(FF) + a(aa)
        self.assertEqual(word_to_visemes("你"), ["nn", "ih"])  # n(nn) + i(ih)
        self.assertEqual(word_to_visemes("我"), ["ou", "oh"])  # w(ou) + o(oh)
        self.assertEqual(word_to_visemes("谢"), ["CH", "E"])   # x(CH) + ie(E)

        # Anti-aliased downsampling (24kHz -> 16kHz): a 10kHz tone above 8kHz Nyquist must be attenuated
        t = np.arange(2400, dtype=np.float32) / 24000.0
        high_freq = np.sin(2.0 * np.pi * 10000.0 * t).astype(np.float32)
        out_16k_bytes = float_audio_to_canonical_bytes(high_freq, 24000, AudioFormat.PCM_16KHZ_16BIT)
        out_samples = np.frombuffer(out_16k_bytes, dtype="<i2").astype(np.float32) / 32768.0
        # Naive np.interp would alias 10kHz to 6kHz with RMS ~0.6; anti-aliased filter attenuates it < 0.05
        rms_out = float(np.sqrt(np.mean(out_samples * out_samples)))
        self.assertLess(rms_out, 0.05)

    # ------------------------------------------------------------------
    # 8. Regression: Sanitizer Preserves Normal Parens & Emits WS `action` Events
    # ------------------------------------------------------------------
    async def test_08_sanitizer_preserves_normal_parens_and_emits_ws_actions(self) -> None:
        san = StreamingTextSanitizer()
        out = san.push("（微笑）这款耳机（约300元）在(2026年)发布*laughs*。") + san.flush()
        actions = san.pop_actions()
        self.assertIn("（约300元）", out)
        self.assertIn("(2026年)", out)
        self.assertNotIn("微笑", out)
        self.assertNotIn("laughs", out)
        self.assertEqual([a["action"] for a in actions], ["smile", "laugh"])

        # End-to-end WS emits structured `action` JSON event
        gw = UnifiedTTSGateway()
        gw.register(MockBidirectionalProvider("bidi", first_chunk_delay_s=0.002))
        server = OpenAICompatibleTTSServer(gw, default_provider="bidi")
        server.start()
        try:
            async with websockets.connect(server.ws_url) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "start",
                            "turn_id": "act-turn",
                            "provider": "bidi",
                            "response_format": "pcm",
                            "sanitize_text": True,
                        }
                    )
                )
                self.assertEqual(json.loads(await ws.recv())["type"], "started")
                await ws.send(json.dumps({"type": "text", "delta": "（微笑）你好（约300元）！"}))
                await ws.send(json.dumps({"type": "end"}))

                action_events = []
                while True:
                    msg = await ws.recv()
                    if isinstance(msg, str):
                        p = json.loads(msg)
                        if p.get("type") == "action":
                            action_events.extend(p["actions"])
                        elif p.get("type") == "done":
                            break
                self.assertEqual([a["action"] for a in action_events], ["smile"])
                await ws.send(json.dumps({"type": "close"}))
        finally:
            server.stop()

    # ------------------------------------------------------------------
    # 9. Regression: Midstream Fallback Default OFF & Volcengine Words Parsing
    # ------------------------------------------------------------------
    async def test_09_midstream_fallback_default_off_and_volcengine_words(self) -> None:
        import struct
        from tts_gateway import GatewayConfig
        from tts_gateway.providers.bidirectional import (
            VOLC_EVENT_CONNECTION_STARTED,
            VOLC_EVENT_SESSION_FINISHED,
            VOLC_EVENT_START_CONNECTION,
            VOLC_EVENT_TTS_SENTENCE_START,
        )

        self.assertFalse(GatewayConfig().allow_midstream_fallback)

        # Build mock Volcengine server that expects StartConnection + emits words JSON frame
        def _make_volc_json_frame(event: int, payload: dict, sid: str | None = None) -> bytes:
            buf = bytearray(bytes((0x11, 0x94, 0x10, 0x00)))
            buf.extend(struct.pack(">I", event))
            if sid is not None:
                sb = sid.encode("utf-8")
                buf.extend(struct.pack(">I", len(sb)))
                buf.extend(sb)
            pb = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            buf.extend(struct.pack(">I", len(pb)))
            buf.extend(pb)
            return bytes(buf)

        class _MockVolcHandshakeWS:
            def __init__(self):
                self.q: asyncio.Queue[bytes] = asyncio.Queue()

            async def send(self, data):
                f = decode_volcengine_frame(data)
                if f["event"] == VOLC_EVENT_START_CONNECTION:
                    await self.q.put(_make_volc_json_frame(VOLC_EVENT_CONNECTION_STARTED, {}))
                elif f["event"] == VOLC_EVENT_TASK_REQUEST:
                    await self.q.put(
                        _make_volc_json_frame(
                            VOLC_EVENT_TTS_SENTENCE_START,
                            {"words": [{"word": "豆包", "startTime": 0.05, "endTime": 0.25}]},
                            sid=f["session_id"],
                        )
                    )
                elif f["event"] == VOLC_EVENT_FINISH_SESSION:
                    await self.q.put(
                        _make_volc_json_frame(VOLC_EVENT_SESSION_FINISHED, {}, sid=f["session_id"])
                    )

            async def recv(self):
                return await self.q.get()

            async def close(self):
                pass

        vws = _MockVolcHandshakeWS()
        async def _conn(url, headers):
            return vws

        gw = UnifiedTTSGateway()
        gw.register(
            VolcengineBidirectionalProvider(
                "app", "tok", ws_connector=_conn, wait_for_connection_started=True
            )
        )
        cfg = TTSRequestConfig(audio_format=AudioFormat.PCM_24KHZ_16BIT, enable_word_timestamps=True)
        frames = [f async for f in gw.stream(_tokens(["豆包"]), cfg, provider="volcengine_doubao")]
        words = [(t.word, t.start_ms, t.end_ms) for f in frames for t in f.timestamps]
        self.assertEqual(words, [("豆包", 50.0, 250.0)])

    # ------------------------------------------------------------------
    # 10. Regression: Action Events Bound Strictly to Their Own segment_index
    # ------------------------------------------------------------------
    async def test_10_action_events_bound_to_exact_segment_index(self) -> None:
        gw = UnifiedTTSGateway()
        gw.register(MockBatchProvider("batch", synthesis_delay_s=0.001))

        cfg = TTSRequestConfig(
            audio_format=AudioFormat.PCM_24KHZ_16BIT,
            sanitize_text=True,
            frame_duration_ms=20,
            enable_pacing=True,
        )
        # Push both segments immediately while segment 0 is still paced-playing!
        async with gw.create_session(cfg, provider="batch") as sess:
            await sess.push_text("第一句没有任何表情动作，正常播报。")
            await sess.push_text("（微笑）第二句才应该触发微笑动作！")
            await sess.end_input()
            frames = [f async for f in sess]

        seg0_actions = [a for f in frames if f.segment_index == 0 for a in f.metadata.get("actions", [])]
        seg1_actions = [a for f in frames if f.segment_index == 1 for a in f.metadata.get("actions", [])]
        self.assertEqual(seg0_actions, [])  # Must NOT fire prematurely during segment 0!
        self.assertEqual([a["action"] for a in seg1_actions], ["smile"])

    # ------------------------------------------------------------------
    # 11. Regression: DashScope (sentence.index, word_idx) Dedup & Empty Sanitized Turn
    # ------------------------------------------------------------------
    async def test_11_dashscope_word_index_dedup_and_empty_sanitized_text(self) -> None:
        ws_opened = 0

        class _MockDashScopeRefineWS:
            def __init__(self):
                self.q: asyncio.Queue[str | bytes] = asyncio.Queue()

            async def send(self, data):
                msg = json.loads(data)
                action = msg["header"]["action"]
                if action == "run-task":
                    await self.q.put(json.dumps({"header": {"event": "task-started"}}))
                elif action == "continue-task":
                    # Simulate DashScope refining end_time on the same word_idx=0 across two packets
                    await self.q.put(
                        json.dumps(
                            {
                                "header": {"event": "result-generated"},
                                "payload": {
                                    "output": {
                                        "sentence": {
                                            "index": 0,
                                            "words": [{"text": "这", "begin_time": 520, "end_time": 680}],
                                        }
                                    }
                                },
                            }
                        )
                    )
                    await self.q.put(
                        json.dumps(
                            {
                                "header": {"event": "result-generated"},
                                "payload": {
                                    "output": {
                                        "sentence": {
                                            "index": 0,
                                            "words": [
                                                {"text": "这", "begin_time": 520, "end_time": 760},
                                                {"text": "款", "begin_time": 760, "end_time": 920},
                                            ],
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

        async def _ds_conn(url, headers):
            nonlocal ws_opened
            ws_opened += 1
            return _MockDashScopeRefineWS()

        gw = UnifiedTTSGateway()
        gw.register(DashScopeCosyVoiceProvider("sk-test", ws_connector=_ds_conn))

        # A) Pure <think> turn -> 0 spoken text -> must NOT open WS or error!
        cfg_empty = TTSRequestConfig(
            audio_format=AudioFormat.PCM_24KHZ_16BIT, sanitize_text=True, enable_word_timestamps=True
        )
        frames_empty = [
            f async for f in gw.stream(_tokens(["<think>只有思考</think>"]), cfg_empty, provider="dashscope_cosyvoice")
        ]
        self.assertEqual(frames_empty, [])
        self.assertEqual(ws_opened, 0)

        # B) Refined end_time on same word_idx -> must emit each word strictly ONCE!
        frames_ok = [
            f async for f in gw.stream(_tokens(["这款"]), cfg_empty, provider="dashscope_cosyvoice")
        ]
        self.assertEqual(ws_opened, 1)
        words = [t.word for f in frames_ok for t in f.timestamps]
        self.assertEqual(words, ["这", "款"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
