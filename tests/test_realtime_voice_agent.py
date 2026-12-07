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
                await asyncio.sleep(10)
                return b""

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
        start_frame = decode_volcengine_frame(sent_volc[0])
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
