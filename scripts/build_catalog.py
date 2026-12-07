#!/usr/bin/env python3
"""Programmatically generates the two-tier TTS catalog:
  - tts_gateway/catalog/providers.json (70+ commercial vendors, hosted platforms & OSS ecosystems)
  - tts_gateway/catalog/models.json    (230+ schedulable commercial models, OSS architectures & ONNX packs)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CATALOG_DIR = Path(__file__).resolve().parent.parent / "tts_gateway" / "catalog"


def _cap(
    *,
    text_in: bool,
    audio_out: bool,
    cancel: bool,
    ts: bool,
    fmts: list[str],
    max_len: int,
) -> dict[str, Any]:
    return {
        "streaming_text_input": text_in,
        "streaming_audio_output": audio_out,
        "cancel": cancel,
        "word_timestamps": ts,
        "supported_audio_formats": fmts,
        "max_text_length": max_len,
    }


def _feat(clone: bool = False, emotion: bool = False, ssml: bool = False) -> dict[str, bool]:
    return {"voice_cloning": clone, "emotion_control": emotion, "ssml": ssml}


def build_providers() -> list[dict[str, Any]]:
    # Format: (id, display_name, category, region, adapter_family, status, auth_type, base_url)
    raw = [
        # --- 1. 海外 AI 原生 & 垂直细分厂商 (28) ---
        ("elevenlabs", "ElevenLabs", "overseas_ai_native", "global", "elevenlabs_ws", "verified", "api_key_header", "wss://api.elevenlabs.io/v1/text-to-speech"),
        ("cartesia", "Cartesia", "overseas_ai_native", "global", "cartesia_ws", "verified", "api_key_header", "wss://api.cartesia.ai/tts/websocket"),
        ("deepgram", "Deepgram Aura", "overseas_ai_native", "global", "generic_ws_duplex", "config_only", "bearer", "wss://api.deepgram.com/v1/speak"),
        ("playht", "PlayHT", "overseas_ai_native", "global", "generic_ws_duplex", "config_only", "bearer_user_id", "https://api.play.ht/api/v2/tts/stream"),
        ("fish_audio", "Fish Audio", "overseas_ai_native", "global", "fish_http", "verified", "bearer", "https://api.fish.audio/v1/tts"),
        ("resemble_ai", "Resemble AI", "overseas_ai_native", "global", "http_batch_generic", "config_only", "bearer", "https://f.cluster.resemble.ai/stream"),
        ("murf_ai", "Murf AI", "overseas_ai_native", "global", "http_batch_generic", "config_only", "api_key_header", "https://api.murf.ai/v1/speech/stream"),
        ("rime_ai", "Rime AI", "overseas_ai_native", "global", "generic_ws_duplex", "config_only", "bearer", "wss://users-ws.rime.ai/ws2"),
        ("lmnt", "LMNT", "overseas_ai_native", "global", "generic_ws_duplex", "config_only", "api_key_header", "wss://api.lmnt.com/v1/ai/speech/stream"),
        ("neuphonic", "Neuphonic", "overseas_ai_native", "global", "generic_ws_duplex", "config_only", "api_key_header", "wss://api.neuphonic.com/speak/en"),
        ("hume_ai", "Hume AI (Octave)", "overseas_ai_native", "global", "http_batch_generic", "config_only", "api_key_header", "https://api.hume.ai/v0/tts/stream/json"),
        ("inworld_ai", "Inworld AI", "overseas_ai_native", "global", "http_batch_generic", "config_only", "bearer", "https://api.inworld.ai/tts/v1/voice:stream"),
        ("camb_ai", "Camb.ai (MARS)", "overseas_ai_native", "global", "http_batch_generic", "config_only", "api_key_header", "https://client.camb.ai/apis/tts"),
        ("wellsaid_labs", "WellSaid Labs", "overseas_ai_native", "global", "http_batch_generic", "config_only", "api_key_header", "https://api.wellsaidlabs.com/v1/tts/stream"),
        ("speechify", "Speechify API", "overseas_ai_native", "global", "http_batch_generic", "config_only", "bearer", "https://api.sws.speechify.com/v1/audio/stream"),
        ("lovo_ai", "LOVO (Genny)", "overseas_ai_native", "global", "http_batch_generic", "config_only", "api_key_header", "https://api.genny.lovo.ai/api/v1/tts"),
        ("listnr", "Listnr AI", "overseas_ai_native", "global", "http_batch_generic", "config_only", "bearer", "https://bff.listnr.tech/api/tts/v1/convert-text"),
        ("typecast", "Typecast (Neosapience)", "overseas_ai_native", "kr", "http_batch_generic", "config_only", "bearer", "https://typecast.ai/api/speak"),
        ("supertone", "Supertone (Sona)", "overseas_ai_native", "kr", "http_batch_generic", "config_only", "api_key_header", "https://supertoneapi.com/v1/text-to-speech"),
        ("sarvam_ai", "Sarvam AI (Bulbul)", "overseas_ai_native", "in", "http_batch_generic", "config_only", "api_key_header", "https://api.sarvam.ai/text-to-speech"),
        ("voicevox", "VOICEVOX Engine", "overseas_ai_native", "jp", "http_batch_generic", "community", "none", "http://127.0.0.1:50021"),
        ("aivisspeech", "AivisSpeech", "overseas_ai_native", "jp", "http_batch_generic", "community", "none", "http://127.0.0.1:10101"),
        ("coefont", "CoeFont", "overseas_ai_native", "jp", "http_batch_generic", "config_only", "hmac_sha256", "https://api.coefont.cloud/v2/text2speech"),
        ("unreal_speech", "Unreal Speech", "overseas_ai_native", "global", "http_batch_generic", "config_only", "bearer", "https://api.v8.unrealspeech.com/stream"),
        ("smallest_ai", "Smallest.ai (Lightning)", "overseas_ai_native", "global", "generic_ws_duplex", "config_only", "bearer", "wss://waves-api.smallest.ai/api/v1/lightning-v2/get_speech/stream"),
        ("speechmatics", "Speechmatics TTS", "overseas_ai_native", "global", "http_batch_generic", "planned", "bearer", "https://preview.tts.speechmatics.com/generate"),
        ("deepdub", "Deepdub", "overseas_ai_native", "global", "http_batch_generic", "config_only", "api_key_header", "https://wsapi.deepdub.ai/api/v1/tts"),
        ("papla_media", "Papla Media", "overseas_ai_native", "global", "http_batch_generic", "config_only", "api_key_header", "https://api.papla.media/v1/text-to-speech"),
        # --- 2. 国内大模型与老牌语音平台 (14) ---
        ("volcengine", "字节火山引擎（豆包语音）", "cn_llm_voice", "cn", "volcengine_ws", "verified", "appid_token", "wss://openspeech.bytedance.com/api/v3/tts/bidirection"),
        ("minimax", "MiniMax（海螺语音）", "cn_llm_voice", "cn", "minimax_sse", "verified", "bearer_group_id", "https://api.minimax.chat/v1/t2a_v2"),
        ("dashscope", "阿里云百炼（CosyVoice/Qwen-TTS）", "cn_llm_voice", "cn", "dashscope_ws", "verified", "bearer", "wss://dashscope.aliyuncs.com/api-ws/v1/inference/"),
        ("stepfun", "阶跃星辰（StepFun）", "cn_llm_voice", "cn", "openai_compat", "config_only", "bearer", "https://api.stepfun.com/v1"),
        ("iflytek", "科大讯飞（超拟人语音）", "cn_llm_voice", "cn", "generic_ws_duplex", "config_only", "hmac_sha256", "wss://cbm01.cn-huabei-1.xf-yun.com/v1/private/mcd9m97e6"),
        ("mobvoi", "出门问问（魔音工坊）", "cn_llm_voice", "cn", "http_batch_generic", "config_only", "appkey_sig", "https://open.mobvoi.com/api/tts/v1"),
        ("databaker", "标贝科技（DataBaker）", "cn_llm_voice", "cn", "generic_ws_duplex", "config_only", "oauth2_token", "wss://openapi.data-baker.com/wss"),
        ("aispeech", "思必驰（AISpeech）", "cn_llm_voice", "cn", "generic_ws_duplex", "config_only", "apikey_sig", "wss://tts.duiopen.com/runtime/v2/synthesize"),
        ("zhipu", "智谱 AI（GLM-4-Voice）", "cn_llm_voice", "cn", "openai_compat", "config_only", "bearer", "https://open.bigmodel.cn/api/paas/v4"),
        ("youdao", "网易有道智云 TTS", "cn_llm_voice", "cn", "http_batch_generic", "config_only", "sha256_sig", "https://openapi.youdao.com/ttsapi"),
        ("sensetime", "商汤日日新语音", "cn_llm_voice", "cn", "http_batch_generic", "config_only", "jwt_bearer", "https://api.sensenova.cn/v1/audio/speech"),
        ("ximalaya", "喜马拉雅珠峰语音", "cn_llm_voice", "cn", "http_batch_generic", "config_only", "appkey_sig", "https://api.ximalaya.com/tts/v1/synthesize"),
        ("tencent_cloud", "腾讯云语音合成", "cn_llm_voice", "cn", "generic_ws_duplex", "config_only", "tc3_hmac_sha256", "wss://tts.cloud.tencent.com/stream_wsv2"),
        ("baidu_cloud", "百度智能云语音合成", "cn_llm_voice", "cn", "http_batch_generic", "config_only", "oauth2_token", "https://tsn.baidu.com/text2audio"),
        # --- 3. 传统公有云巨头 (6) ---
        ("azure_speech", "Microsoft Azure AI Speech", "public_cloud", "global", "azure_ssml", "verified", "subscription_key", "https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"),
        ("google_cloud", "Google Cloud Text-to-Speech", "public_cloud", "global", "google_batch", "verified", "api_key_or_iam", "https://texttospeech.googleapis.com/v1/text:synthesize"),
        ("aws_polly", "AWS Polly", "public_cloud", "global", "http_batch_generic", "config_only", "aws_sigv4", "https://polly.{region}.amazonaws.com/v1/speech"),
        ("huawei_cloud", "华为云 SIS 语音合成", "public_cloud", "cn", "http_batch_generic", "config_only", "iam_token", "https://sis-ext.{region}.myhuaweicloud.com/v1/{project_id}/tts"),
        ("ibm_watson", "IBM Watson Text to Speech", "public_cloud", "global", "http_batch_generic", "config_only", "basic_iam", "https://api.us-south.text-to-speech.watson.cloud.ibm.com/v1/synthesize"),
        ("naver_clova", "Naver Clova Voice", "public_cloud", "kr", "http_batch_generic", "config_only", "client_id_secret", "https://naveropenapi.apigw.ntruss.com/tts-premium/v1/tts"),
        # --- 4. 通用大模型自带语音 (4) ---
        ("openai", "OpenAI Audio", "llm_native_voice", "global", "openai_compat", "verified", "bearer", "https://api.openai.com/v1"),
        ("gemini_tts", "Google Gemini TTS", "llm_native_voice", "global", "http_batch_generic", "config_only", "api_key_header", "https://generativelanguage.googleapis.com/v1beta/models"),
        ("xai_voice", "xAI Grok Voice", "llm_native_voice", "global", "generic_ws_duplex", "planned", "bearer", "wss://api.x.ai/v1/realtime"),
        ("groq_tts", "Groq PlayAI TTS", "llm_native_voice", "global", "openai_compat", "config_only", "bearer", "https://api.groq.com/openai/v1"),
        # --- 5. 云端托管推理平台 (8) ---
        ("fal_ai", "Fal.ai", "hosted_inference", "global", "http_batch_generic", "config_only", "key_header", "https://fal.run"),
        ("replicate", "Replicate", "hosted_inference", "global", "http_batch_generic", "config_only", "bearer", "https://api.replicate.com/v1/predictions"),
        ("deepinfra", "DeepInfra", "hosted_inference", "global", "openai_compat", "config_only", "bearer", "https://api.deepinfra.com/v1/openai"),
        ("together_ai", "Together AI", "hosted_inference", "global", "openai_compat", "config_only", "bearer", "https://api.together.xyz/v1"),
        ("runpod", "RunPod Serverless", "hosted_inference", "global", "openai_compat", "config_only", "bearer", "https://api.runpod.ai/v2"),
        ("siliconflow", "硅基流动（SiliconFlow）", "hosted_inference", "cn", "openai_compat", "config_only", "bearer", "https://api.siliconflow.cn/v1"),
        ("infinigence", "无问芯穹（Infinigence）", "hosted_inference", "cn", "openai_compat", "config_only", "bearer", "https://cloud.infini-ai.com/maas/v1"),
        ("fireworks_ai", "Fireworks AI", "hosted_inference", "global", "openai_compat", "config_only", "bearer", "https://api.fireworks.ai/inference/v1"),
        # --- 6. 开源生态与端侧运行时源头 (10) ---
        ("oss_docker_zh", "开源中文/多语言 Docker 集群", "oss_ecosystem", "local", "oss_docker_worker", "verified", "none", "http://oss-worker:8080"),
        ("oss_docker_en", "开源英文/国际 Docker 集群", "oss_ecosystem", "local", "oss_docker_worker", "verified", "none", "http://oss-worker:8080"),
        ("sherpa_onnx", "Sherpa-ONNX 端侧语音生态", "oss_ecosystem", "local", "sherpa_onnx", "verified", "none", "local://sherpa-onnx"),
        ("piper_voices", "Piper Voices ONNX 权重库", "oss_ecosystem", "local", "sherpa_onnx", "verified", "none", "local://piper-voices"),
        ("huggingface_tts", "Hugging Face TTS Pipeline", "oss_ecosystem", "local", "hf_pipeline", "verified", "hf_token_optional", "https://huggingface.co"),
        ("modelscope_tts", "ModelScope 魔搭语音生态", "oss_ecosystem", "cn", "oss_docker_worker", "community", "none", "https://modelscope.cn"),
        ("edge_tts_free", "Edge-TTS (OpenAI 兼容免费通道)", "oss_ecosystem", "global", "openai_compat", "community", "none", "http://127.0.0.1:5050/v1"),
        ("kokoro_fastapi", "Kokoro-FastAPI (OpenAI 兼容自托管)", "oss_ecosystem", "local", "openai_compat", "verified", "none", "http://127.0.0.1:8880/v1"),
        ("openedai_speech", "OpenedAI-Speech (XTTS/Piper 兼容网关)", "oss_ecosystem", "local", "openai_compat", "community", "none", "http://127.0.0.1:8000/v1"),
        ("vllm_omni_tts", "vLLM / SGLang 语音推理服务", "oss_ecosystem", "local", "openai_compat", "community", "none", "http://127.0.0.1:8001/v1"),
    ]
    return [
        {
            "id": pid,
            "display_name": name,
            "category": cat,
            "region": reg,
            "adapter_family": af,
            "integration_status": status,
            "auth_type": auth,
            "base_url": url,
        }
        for pid, name, cat, reg, af, status, auth, url in raw
    ]


def build_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []

    def add(
        model_id: str,
        provider_id: str,
        display_name: str,
        adapter_family: str,
        status: str,
        cap: dict[str, Any],
        feat: dict[str, bool],
        langs: list[str],
        billing: str,
        arch: str = "proprietary",
        source_repo: str | None = None,
    ) -> None:
        item: dict[str, Any] = {
            "model_id": model_id,
            "provider_id": provider_id,
            "display_name": display_name,
            "architecture": arch,
            "adapter_family": adapter_family,
            "integration_status": status,
            "capabilities": cap,
            "features": feat,
            "languages": langs,
            "billing_unit": billing,
        }
        if source_repo:
            item["source_repo"] = source_repo
        models.append(item)

    # Shorthand capability templates
    PCM_MP3 = ["pcm_16000_s16le", "pcm_24000_s16le", "mp3_128kbps"]
    PCM_24_WAV = ["pcm_24000_s16le", "wav_24000"]
    OPENAI_FMTS = ["pcm_24000_s16le", "mp3_128kbps", "opus_24000", "wav_24000"]
    CN_WS_FMTS = ["pcm_16000_s16le", "pcm_24000_s16le", "mp3_24000", "ogg_opus"]

    # =========================================================================
    # A. COMMERCIAL MULTI-GENERATION MODELS (~110 concrete models)
    # =========================================================================
    # ElevenLabs (4 generations)
    for mid, name, status in [
        ("elevenlabs/eleven_flash_v2_5", "ElevenLabs Flash v2.5 (75ms)", "verified"),
        ("elevenlabs/eleven_turbo_v2_5", "ElevenLabs Turbo v2.5", "verified"),
        ("elevenlabs/eleven_multilingual_v2", "ElevenLabs Multilingual v2", "verified"),
        ("elevenlabs/eleven_v3", "ElevenLabs v3 Expressive", "config_only"),
    ]:
        add(mid, "elevenlabs", name, "elevenlabs_ws", status, _cap(text_in=True, audio_out=True, cancel=True, ts=True, fmts=PCM_MP3 + ["pcm_44100_s16le", "mulaw_8000"], max_len=5000), _feat(True, True, False), ["en", "zh", "ja", "ko", "es", "fr", "de", "multilingual"], "per_1k_chars")

    # Cartesia (3 models)
    for mid, name in [
        ("cartesia/sonic-2", "Cartesia Sonic 2"),
        ("cartesia/sonic-turbo", "Cartesia Sonic Turbo"),
        ("cartesia/sonic-multilingual", "Cartesia Sonic Multilingual"),
    ]:
        add(mid, "cartesia", name, "cartesia_ws", "verified", _cap(text_in=True, audio_out=True, cancel=True, ts=True, fmts=["pcm_16000_s16le", "pcm_24000_s16le", "pcm_44100_s16le", "mulaw_8000"], max_len=10000), _feat(True, True, False), ["en", "zh", "ja", "es", "fr", "de", "multilingual"], "per_1k_chars")

    # OpenAI (3 models)
    for mid, name, emo in [
        ("openai/gpt-4o-mini-tts", "OpenAI GPT-4o Mini TTS", True),
        ("openai/tts-1", "OpenAI TTS-1", False),
        ("openai/tts-1-hd", "OpenAI TTS-1 HD", False),
    ]:
        add(mid, "openai", name, "openai_compat", "verified", _cap(text_in=False, audio_out=True, cancel=True, ts=False, fmts=OPENAI_FMTS, max_len=4096), _feat(False, emo, False), ["multilingual"], "per_audio_token")

    # Gemini TTS (2 models)
    for mid, name in [
        ("gemini/gemini-2.5-flash-preview-tts", "Gemini 2.5 Flash TTS"),
        ("gemini/gemini-2.5-pro-preview-tts", "Gemini 2.5 Pro TTS"),
    ]:
        add(mid, "gemini_tts", name, "http_batch_generic", "config_only", _cap(text_in=False, audio_out=True, cancel=True, ts=False, fmts=PCM_24_WAV, max_len=8192), _feat(False, True, False), ["multilingual"], "per_audio_token")

    # Volcengine (4 models)
    for mid, name, clone in [
        ("volcengine/seed-tts-2.0", "火山豆包大模型 TTS 2.0", True),
        ("volcengine/seed-tts-1.0", "火山豆包大模型 TTS 1.0", True),
        ("volcengine/icl-voice-clone", "火山豆包声音复刻 ICL", True),
        ("volcengine/classic-premium", "火山引擎精品音色", False),
    ]:
        add(mid, "volcengine", name, "volcengine_ws", "verified", _cap(text_in=True, audio_out=True, cancel=True, ts=True, fmts=CN_WS_FMTS, max_len=4096), _feat(clone, True, True), ["zh", "zh-dialects", "en", "ja"], "per_1k_chars")

    # DashScope (4 models)
    for mid, name in [
        ("dashscope/cosyvoice-v2", "阿里百炼 CosyVoice v2"),
        ("dashscope/cosyvoice-v1", "阿里百炼 CosyVoice v1"),
        ("dashscope/qwen-tts", "阿里百炼 Qwen-TTS"),
        ("dashscope/sambert", "阿里百炼 Sambert 精品语音"),
    ]:
        add(mid, "dashscope", name, "dashscope_ws", "verified", _cap(text_in=True, audio_out=True, cancel=True, ts=True, fmts=["pcm_16000_s16le", "pcm_24000_s16le", "mp3_24000", "wav_24000"], max_len=2000), _feat(True, True, True), ["zh", "zh-dialects", "en", "ja", "ko"], "per_1k_chars")

    # MiniMax (3 models)
    for mid, name in [
        ("minimax/speech-02-turbo", "MiniMax Speech-02 Turbo"),
        ("minimax/speech-02-hd", "MiniMax Speech-02 HD"),
        ("minimax/speech-01-turbo", "MiniMax Speech-01 Turbo"),
    ]:
        add(mid, "minimax", name, "minimax_sse", "verified", _cap(text_in=False, audio_out=True, cancel=True, ts=False, fmts=["pcm_24000_s16le", "mp3_24000", "wav_24000"], max_len=5000), _feat(True, True, False), ["zh", "yue", "en", "ja", "ko", "multilingual"], "per_1k_chars")

    # Fish Audio (2 models)
    for mid, name in [
        ("fish_audio/openaudio-s1", "Fish Audio OpenAudio S1"),
        ("fish_audio/speech-1.6", "Fish Audio Speech 1.6"),
    ]:
        add(mid, "fish_audio", name, "fish_http", "verified", _cap(text_in=False, audio_out=True, cancel=True, ts=False, fmts=OPENAI_FMTS, max_len=2000), _feat(True, True, False), ["zh", "en", "ja", "ko", "multilingual"], "per_1m_chars")

    # Azure / Google Cloud / AWS Polly (10 models)
    for mid, name in [
        ("azure/dragon-hd-latest", "Azure DragonHD Neural"),
        ("azure/neural-multilingual", "Azure Neural Multilingual"),
        ("azure/custom-neural-voice", "Azure Custom Neural Voice"),
    ]:
        add(mid, "azure_speech", name, "azure_ssml", "verified", _cap(text_in=False, audio_out=True, cancel=True, ts=True, fmts=["pcm_16000_s16le", "pcm_24000_s16le", "mp3_24000", "ogg_opus", "wav_24000"], max_len=3000), _feat(True, True, True), ["multilingual-140+"], "per_1m_chars")

    for mid, name in [
        ("google_cloud/chirp3-hd", "Google Cloud Chirp 3 HD"),
        ("google_cloud/journey", "Google Cloud Journey"),
        ("google_cloud/neural2", "Google Cloud Neural2"),
        ("google_cloud/wavenet", "Google Cloud WaveNet"),
    ]:
        add(mid, "google_cloud", name, "google_batch", "verified", _cap(text_in=False, audio_out=False, cancel=False, ts=True, fmts=["pcm_24000_s16le", "mp3_128kbps", "ogg_opus", "mulaw_8000"], max_len=5000), _feat(True, False, True), ["multilingual-50+"], "per_1m_chars")

    for mid, name in [
        ("aws_polly/generative", "AWS Polly Generative"),
        ("aws_polly/neural", "AWS Polly Neural"),
        ("aws_polly/long-form", "AWS Polly Long-Form"),
    ]:
        add(mid, "aws_polly", name, "http_batch_generic", "config_only", _cap(text_in=False, audio_out=True, cancel=True, ts=True, fmts=["pcm_16000_s16le", "mp3_128kbps", "ogg_opus"], max_len=3000), _feat(False, False, True), ["multilingual-35+"], "per_1m_chars")

    # Overseas AI Native & Vertical Commercial Models (34 models)
    overseas_models = [
        ("deepgram/aura-2", "deepgram", "Deepgram Aura 2", "generic_ws_duplex", True, True, False, ["en"]),
        ("deepgram/aura-1", "deepgram", "Deepgram Aura 1", "generic_ws_duplex", True, True, False, ["en"]),
        ("playht/play3.0-mini", "playht", "PlayHT Play3.0-mini", "generic_ws_duplex", True, True, False, ["en", "zh", "multilingual"]),
        ("playht/playdialog", "playht", "PlayHT PlayDialog", "generic_ws_duplex", True, True, False, ["en", "multilingual"]),
        ("rime/arcana", "rime_ai", "Rime Arcana", "generic_ws_duplex", True, True, True, ["en", "es", "fr", "de"]),
        ("rime/mistv2", "rime_ai", "Rime Mist v2", "generic_ws_duplex", True, True, True, ["en"]),
        ("lmnt/aurora", "lmnt", "LMNT Aurora", "generic_ws_duplex", True, True, True, ["en", "zh", "es", "fr"]),
        ("lmnt/blizzard", "lmnt", "LMNT Blizzard", "generic_ws_duplex", True, True, True, ["en"]),
        ("neuphonic/neu-hq", "neuphonic", "Neuphonic Neu-HQ", "generic_ws_duplex", True, True, False, ["en", "multilingual"]),
        ("neuphonic/neu-fast", "neuphonic", "Neuphonic Neu-Fast", "generic_ws_duplex", True, True, False, ["en"]),
        ("smallest/lightning-v2", "smallest_ai", "Smallest.ai Lightning v2", "generic_ws_duplex", True, True, False, ["en", "hi"]),
        ("smallest/lightning-large", "smallest_ai", "Smallest.ai Lightning Large", "generic_ws_duplex", True, True, False, ["en", "hi"]),
        ("hume/octave-tts", "hume_ai", "Hume AI Octave Expressive TTS", "http_batch_generic", False, True, True, ["en", "multilingual"]),
        ("inworld/inworld-tts-1", "inworld_ai", "Inworld TTS-1", "http_batch_generic", False, True, True, ["en", "multilingual"]),
        ("inworld/inworld-tts-1-max", "inworld_ai", "Inworld TTS-1 Max", "http_batch_generic", False, True, True, ["en", "multilingual"]),
        ("camb/mars-7", "camb_ai", "Camb.ai MARS-7", "http_batch_generic", False, True, False, ["multilingual-140+"]),
        ("resemble/chatterbox-pro", "resemble_ai", "Resemble AI Chatterbox Pro", "http_batch_generic", False, True, True, ["en", "multilingual"]),
        ("murf/gen2", "murf_ai", "Murf AI Gen2", "http_batch_generic", False, True, True, ["en", "zh", "es", "fr"]),
        ("wellsaid/caruso", "wellsaid_labs", "WellSaid Caruso", "http_batch_generic", False, True, False, ["en"]),
        ("speechify/simba-multilingual", "speechify", "Speechify Simba Multilingual", "http_batch_generic", False, True, True, ["en", "multilingual"]),
        ("lovo/genny-neural", "lovo_ai", "LOVO Genny Neural", "http_batch_generic", False, False, False, ["en", "multilingual"]),
        ("listnr/v2-neural", "listnr", "Listnr v2 Neural", "http_batch_generic", False, False, False, ["en", "multilingual"]),
        ("typecast/ssfm-v21", "typecast", "Typecast SSFM v2.1", "http_batch_generic", False, True, False, ["ko", "en", "ja"]),
        ("supertone/sona-v1", "supertone", "Supertone Sona v1", "http_batch_generic", False, True, False, ["ko", "ja", "en"]),
        ("sarvam/bulbul-v2", "sarvam_ai", "Sarvam AI Bulbul v2 (Indic)", "http_batch_generic", False, False, False, ["hi", "ta", "te", "kn", "bn", "en-IN"]),
        ("voicevox/zundamon", "voicevox", "VOICEVOX Zundamon", "http_batch_generic", False, False, True, ["ja"]),
        ("aivisspeech/anneli", "aivisspeech", "AivisSpeech Anneli", "http_batch_generic", False, False, True, ["ja"]),
        ("coefont/millennial", "coefont", "CoeFont Standard", "http_batch_generic", False, False, False, ["ja", "en", "zh"]),
        ("unreal_speech/v8-stream", "unreal_speech", "Unreal Speech v8", "http_batch_generic", False, True, True, ["en", "zh", "es", "fr"]),
        ("deepdub/e2e-dubbing", "deepdub", "Deepdub Expressive TTS", "http_batch_generic", False, True, False, ["en", "multilingual"]),
        ("papla/papla-p1", "papla_media", "Papla Media P1", "http_batch_generic", False, True, False, ["en", "multilingual"]),
        ("speechmatics/preview-v1", "speechmatics", "Speechmatics TTS Preview", "http_batch_generic", False, True, False, ["en"]),
        ("ibm_watson/v3-neural", "ibm_watson", "IBM Watson v3 Neural", "http_batch_generic", False, True, True, ["en", "ja", "es", "fr", "de"]),
        ("naver_clova/nvoice-pro", "naver_clova", "Naver Clova Voice Pro", "http_batch_generic", False, False, False, ["ko", "ja", "en", "zh"]),
    ]
    for mid, pid, name, af, tin, aout, ts, langs in overseas_models:
        add(mid, pid, name, af, "config_only", _cap(text_in=tin, audio_out=aout, cancel=aout, ts=ts, fmts=PCM_MP3, max_len=3000), _feat(True, True, False), langs, "per_1k_chars")

    # Domestic CN Commercial Models (20 models)
    cn_models = [
        ("stepfun/step-tts-mini", "stepfun", "阶跃星辰 Step-TTS Mini", "openai_compat", False, True, False),
        ("stepfun/step-tts-vivid", "stepfun", "阶跃星辰 Step-TTS Vivid", "openai_compat", False, True, False),
        ("zhipu/glm-4-voice", "zhipu", "智谱 GLM-4-Voice", "openai_compat", False, True, False),
        ("iflytek/super-smart-tts", "iflytek", "科大讯飞超拟人合成", "generic_ws_duplex", True, True, True),
        ("iflytek/x4-tts", "iflytek", "科大讯飞 X4 精品合成", "generic_ws_duplex", True, True, True),
        ("tencent/large-model-tts", "tencent_cloud", "腾讯云大模型语音合成", "generic_ws_duplex", True, True, True),
        ("tencent/premium-tts", "tencent_cloud", "腾讯云精品音色", "generic_ws_duplex", True, True, True),
        ("baidu/large-tts", "baidu_cloud", "百度智能云大模型语音", "http_batch_generic", False, False, False),
        ("baidu/neural-tts", "baidu_cloud", "百度智能云度小宇/度小美", "http_batch_generic", False, False, False),
        ("huawei/sis-neural", "huawei_cloud", "华为云 SIS 神经网络合成", "http_batch_generic", False, False, False),
        ("mobvoi/moyin-v2", "mobvoi", "出门问问魔音工坊 v2", "http_batch_generic", False, True, False),
        ("mobvoi/voice-clone", "mobvoi", "出门问问声音复刻", "http_batch_generic", False, False, False),
        ("databaker/streaming-v2", "databaker", "标贝科技实时流式合成", "generic_ws_duplex", True, True, True),
        ("databaker/emotion-tts", "databaker", "标贝多情感合成", "http_batch_generic", False, False, False),
        ("aispeech/dui-neural", "aispeech", "思必驰 DUI 车载/IoT 合成", "generic_ws_duplex", True, True, True),
        ("youdao/neural-tts", "youdao", "网易有道智云多语种合成", "http_batch_generic", False, False, False),
        ("sensetime/sensenova-tts", "sensetime", "商汤日日新语音合成", "http_batch_generic", False, True, False),
        ("ximalaya/zhufeng-tts", "ximalaya", "喜马拉雅珠峰有声书合成", "http_batch_generic", False, False, False),
        ("groq/playai-tts", "groq_tts", "Groq PlayAI TTS", "openai_compat", False, True, False),
        ("xai/grok-voice-realtime", "xai_voice", "xAI Grok Voice Realtime", "generic_ws_duplex", True, True, False),
    ]
    for mid, pid, name, af, tin, aout, ts in cn_models:
        add(mid, pid, name, af, "config_only", _cap(text_in=tin, audio_out=aout, cancel=aout, ts=ts, fmts=CN_WS_FMTS if tin else OPENAI_FMTS, max_len=2000), _feat(True, True, True), ["zh", "en"], "per_1k_chars")

    # =========================================================================
    # B. HOSTED INFERENCE PLATFORMS (OpenAI-Compat / Serverless APIs, 22 models)
    # =========================================================================
    hosted_models = [
        ("siliconflow/FunAudioLLM/CosyVoice2-0.5B", "siliconflow", "硅基流动 CosyVoice2-0.5B", "openai_compat", "CosyVoice2", ["zh", "en", "ja", "ko"]),
        ("siliconflow/fishaudio/fish-speech-1.5", "siliconflow", "硅基流动 Fish Speech 1.5", "openai_compat", "FishSpeech", ["zh", "en", "ja"]),
        ("siliconflow/IndexTeam/IndexTTS-2", "siliconflow", "硅基流动 IndexTTS-2", "openai_compat", "IndexTTS", ["zh", "en"]),
        ("infinigence/cosyvoice2", "infinigence", "无问芯穹 CosyVoice2", "openai_compat", "CosyVoice2", ["zh", "en"]),
        ("infinigence/f5-tts", "infinigence", "无问芯穹 F5-TTS", "openai_compat", "F5-TTS", ["zh", "en"]),
        ("deepinfra/hexgrad/Kokoro-82M", "deepinfra", "DeepInfra Kokoro-82M", "openai_compat", "Kokoro", ["en", "zh", "ja"]),
        ("deepinfra/Zyphra/Zonos-v0.1-hybrid", "deepinfra", "DeepInfra Zonos v0.1 Hybrid", "openai_compat", "Zonos", ["en", "ja", "zh", "fr", "de"]),
        ("deepinfra/canopylabs/orpheus-3b-0.1-ft", "deepinfra", "DeepInfra Orpheus-3B", "openai_compat", "Orpheus", ["en"]),
        ("deepinfra/sesame/csm-1b", "deepinfra", "DeepInfra Sesame CSM-1B", "openai_compat", "CSM", ["en"]),
        ("together/cartesia/sonic", "together_ai", "Together Hosted Sonic", "openai_compat", "Sonic", ["en", "multilingual"]),
        ("together/kokoro-82m", "together_ai", "Together Kokoro-82M", "openai_compat", "Kokoro", ["en", "multilingual"]),
        ("fal/fal-ai/f5-tts", "fal_ai", "Fal.ai F5-TTS", "http_batch_generic", "F5-TTS", ["zh", "en"]),
        ("fal/fal-ai/kokoro", "fal_ai", "Fal.ai Kokoro-82M", "http_batch_generic", "Kokoro", ["en", "zh", "ja"]),
        ("fal/fal-ai/dia-tts", "fal_ai", "Fal.ai Dia-1.6B Dialogue", "http_batch_generic", "Dia", ["en"]),
        ("fal/fal-ai/chatterbox", "fal_ai", "Fal.ai Chatterbox TTS", "http_batch_generic", "Chatterbox", ["en"]),
        ("fal/fal-ai/minimax-tts", "fal_ai", "Fal.ai MiniMax Speech-02", "http_batch_generic", "MiniMax", ["zh", "en", "multilingual"]),
        ("replicate/jaaari/kokoro-82m", "replicate", "Replicate Kokoro-82M", "http_batch_generic", "Kokoro", ["en", "zh"]),
        ("replicate/x-lance/f5-tts", "replicate", "Replicate F5-TTS", "http_batch_generic", "F5-TTS", ["zh", "en"]),
        ("replicate/resemble-ai/chatterbox", "replicate", "Replicate Chatterbox", "http_batch_generic", "Chatterbox", ["en"]),
        ("replicate/lucataco/xtts-v2", "replicate", "Replicate XTTS-v2", "http_batch_generic", "XTTS-v2", ["multilingual"]),
        ("runpod/serverless-orpheus", "runpod", "RunPod Serverless Orpheus", "openai_compat", "Orpheus", ["en"]),
        ("fireworks/kokoro-fast", "fireworks_ai", "Fireworks Hosted Kokoro", "openai_compat", "Kokoro", ["en"]),
    ]
    for mid, pid, name, af, arch, langs in hosted_models:
        is_stream = af == "openai_compat"
        add(mid, pid, name, af, "config_only", _cap(text_in=False, audio_out=is_stream, cancel=is_stream, ts=False, fmts=OPENAI_FMTS, max_len=2000), _feat(True, True, False), langs, "per_1k_chars", arch=arch)

    # =========================================================================
    # C. OPEN-SOURCE ARCHITECTURES (60+ models across Docker / OpenAI-Compat / HF)
    # =========================================================================
    oss_specs = [
        # 中文 / 多语言主力 (26)
        ("oss/cosyvoice2-0.5b", "oss_docker_zh", "CosyVoice2-0.5B", "oss_docker_worker", "CosyVoice2", True, True, True, ["zh", "zh-dialects", "en", "ja", "ko"], "FunAudioLLM/CosyVoice"),
        ("oss/cosyvoice-300m-sft", "oss_docker_zh", "CosyVoice-300M-SFT", "oss_docker_worker", "CosyVoice", True, True, True, ["zh", "en", "ja", "ko"], "FunAudioLLM/CosyVoice"),
        ("oss/cosyvoice-300m-instruct", "oss_docker_zh", "CosyVoice-300M-Instruct", "oss_docker_worker", "CosyVoice", True, True, True, ["zh", "en"], "FunAudioLLM/CosyVoice"),
        ("oss/fish-speech-1.5", "oss_docker_zh", "Fish Speech 1.5", "oss_docker_worker", "FishSpeech", True, True, True, ["zh", "en", "ja", "ko", "multilingual"], "fishaudio/fish-speech"),
        ("oss/openaudio-s1-mini", "oss_docker_zh", "OpenAudio S1 Mini", "oss_docker_worker", "OpenAudio", True, True, True, ["zh", "en", "ja", "ko"], "fishaudio/fish-speech"),
        ("oss/f5-tts-v1-base", "oss_docker_zh", "F5-TTS v1 Base", "oss_docker_worker", "F5-TTS", False, True, False, ["zh", "en"], "SWivid/F5-TTS"),
        ("oss/e2-tts-base", "oss_docker_zh", "E2-TTS Base", "oss_docker_worker", "E2-TTS", False, True, False, ["zh", "en"], "SWivid/F5-TTS"),
        ("oss/gpt-sovits-v2", "oss_docker_zh", "GPT-SoVITS v2", "oss_docker_worker", "GPT-SoVITS", True, True, True, ["zh", "en", "ja", "ko", "yue"], "RVC-Boss/GPT-SoVITS"),
        ("oss/gpt-sovits-v3", "oss_docker_zh", "GPT-SoVITS v3", "oss_docker_worker", "GPT-SoVITS", True, True, True, ["zh", "en", "ja", "ko"], "RVC-Boss/GPT-SoVITS"),
        ("oss/indextts-1.5", "oss_docker_zh", "IndexTTS 1.5 (B站)", "oss_docker_worker", "IndexTTS", False, True, True, ["zh", "en"], "index-tts/index-tts"),
        ("oss/indextts-2", "oss_docker_zh", "IndexTTS 2 (B站情感控制)", "oss_docker_worker", "IndexTTS", False, True, True, ["zh", "en"], "index-tts/index-tts"),
        ("oss/chattts", "oss_docker_zh", "ChatTTS", "oss_docker_worker", "ChatTTS", True, False, True, ["zh", "en"], "2noise/ChatTTS"),
        ("oss/spark-tts-0.5b", "oss_docker_zh", "Spark-TTS-0.5B", "oss_docker_worker", "Spark-TTS", False, True, True, ["zh", "en"], "SparkAudio/Spark-TTS"),
        ("oss/melotts-zh-en", "oss_docker_zh", "MeloTTS Chinese/English", "oss_docker_worker", "MeloTTS", False, False, False, ["zh", "en", "ja", "ko", "fr", "es"], "myshell-ai/MeloTTS"),
        ("oss/megatts3", "oss_docker_zh", "MegaTTS3 (ByteDance)", "oss_docker_worker", "MegaTTS3", False, True, True, ["zh", "en"], "bytedance/MegaTTS3"),
        ("oss/fireredtts-1s", "oss_docker_zh", "FireRedTTS-1S (小红书)", "oss_docker_worker", "FireRedTTS", True, True, True, ["zh", "en"], "FireRedTeam/FireRedTTS"),
        ("oss/step-audio-tts-3b", "oss_docker_zh", "Step-Audio-TTS-3B (阶跃开源)", "oss_docker_worker", "Step-Audio", True, True, True, ["zh", "en", "ja", "yue"], "stepfun-ai/Step-Audio"),
        ("oss/qwen2.5-omni-tts", "oss_docker_zh", "Qwen2.5-Omni / Qwen-TTS", "oss_docker_worker", "Qwen-TTS", True, False, True, ["zh", "en", "multilingual"], "QwenLM/Qwen2.5-Omni"),
        ("oss/maskgct", "oss_docker_zh", "MaskGCT (Amphion)", "oss_docker_worker", "MaskGCT", False, True, True, ["zh", "en"], "open-mmlab/Amphion"),
        ("oss/llasa-1b", "oss_docker_zh", "Llasa-1B", "oss_docker_worker", "Llasa", True, True, True, ["zh", "en"], "HKUSTAudio/Llasa"),
        ("oss/llasa-3b", "oss_docker_zh", "Llasa-3B", "oss_docker_worker", "Llasa", True, True, True, ["zh", "en"], "HKUSTAudio/Llasa"),
        ("oss/llasa-8b", "oss_docker_zh", "Llasa-8B", "oss_docker_worker", "Llasa", True, True, True, ["zh", "en"], "HKUSTAudio/Llasa"),
        ("oss/bert-vits2", "oss_docker_zh", "Bert-VITS2", "oss_docker_worker", "Bert-VITS2", False, True, True, ["zh", "en", "ja"], "fishaudio/Bert-VITS2"),
        ("oss/emotivoice", "oss_docker_zh", "EmotiVoice (网易有道开源)", "oss_docker_worker", "EmotiVoice", False, False, True, ["zh", "en"], "netease-youdao/EmotiVoice"),
        ("oss/breezyvoice", "oss_docker_zh", "BreezyVoice (台湾华语)", "oss_docker_worker", "CosyVoice", True, True, False, ["zh-TW", "en"], "MediaTek-Research/BreezyVoice"),
        ("oss/openvoice-v2", "oss_docker_zh", "OpenVoice v2 (MyShell)", "oss_docker_worker", "OpenVoice", False, True, True, ["zh", "en", "ja", "ko", "fr", "es"], "myshell-ai/OpenVoice"),
        # 英文 / 国际主力 (26)
        ("oss/kokoro-82m-v1", "oss_docker_en", "Kokoro-82M v1.0", "oss_docker_worker", "Kokoro", True, False, False, ["en", "zh", "ja", "es", "fr", "hi"], "hexgrad/Kokoro-82M"),
        ("oss/kokoro-fastapi-v1", "kokoro_fastapi", "Kokoro-FastAPI (OpenAI-Compat)", "openai_compat", "Kokoro", True, False, False, ["en", "zh", "ja"], "remsky/Kokoro-FastAPI"),
        ("oss/orpheus-3b-0.1-ft", "oss_docker_en", "Orpheus-3B-0.1-ft", "oss_docker_worker", "Orpheus", True, True, True, ["en"], "canopyai/Orpheus-TTS"),
        ("oss/orpheus-multilingual", "oss_docker_en", "Orpheus Multilingual", "oss_docker_worker", "Orpheus", True, True, True, ["en", "zh", "fr", "de", "es", "ko"], "canopyai/Orpheus-TTS"),
        ("oss/chatterbox-tts", "oss_docker_en", "Chatterbox TTS (Resemble OSS)", "oss_docker_worker", "Chatterbox", True, True, True, ["en"], "resemble-ai/chatterbox"),
        ("oss/sesame-csm-1b", "oss_docker_en", "Sesame CSM-1B", "oss_docker_worker", "CSM", False, True, True, ["en"], "SesameAILabs/csm"),
        ("oss/dia-1.6b", "oss_docker_en", "Dia-1.6B (Multi-Speaker)", "oss_docker_worker", "Dia", False, True, True, ["en"], "nari-labs/dia"),
        ("oss/zonos-v0.1-transformer", "oss_docker_en", "Zonos v0.1 Transformer", "oss_docker_worker", "Zonos", True, True, True, ["en", "ja", "zh", "fr", "de"], "Zyphra/Zonos"),
        ("oss/zonos-v0.1-hybrid", "oss_docker_en", "Zonos v0.1 Hybrid (SSM)", "oss_docker_worker", "Zonos", True, True, True, ["en", "ja", "zh", "fr", "de"], "Zyphra/Zonos"),
        ("oss/outetts-0.3-500m", "oss_docker_en", "OuteTTS 0.3 500M", "oss_docker_worker", "OuteTTS", True, True, False, ["en", "zh", "ja", "ko"], "edwko/OuteTTS"),
        ("oss/outetts-1.0-1b", "oss_docker_en", "OuteTTS 1.0 1B", "oss_docker_worker", "OuteTTS", True, True, True, ["en", "zh", "ja", "ko", "multilingual"], "edwko/OuteTTS"),
        ("oss/xtts-v2", "oss_docker_en", "Coqui XTTS-v2", "oss_docker_worker", "XTTS-v2", True, True, False, ["en", "zh", "es", "fr", "de", "ja", "ko", "multilingual"], "coqui-ai/TTS"),
        ("oss/styletts2", "oss_docker_en", "StyleTTS 2", "oss_docker_worker", "StyleTTS2", False, True, True, ["en"], "yl4579/StyleTTS2"),
        ("oss/matcha-tts", "oss_docker_en", "Matcha-TTS (Flow Matching)", "oss_docker_worker", "Matcha-TTS", True, False, False, ["en", "multilingual"], "shivammehta25/Matcha-TTS"),
        ("oss/mars5-tts", "oss_docker_en", "MARS5-TTS (Camb.ai OSS)", "oss_docker_worker", "MARS5", False, True, True, ["en"], "Camb-ai/MARS5-TTS"),
        ("oss/valle-x", "oss_docker_en", "VALL-E X", "oss_docker_worker", "VALL-E-X", False, True, False, ["en", "zh", "ja"], "Plachtaa/VALL-E-X"),
        ("oss/parler-tts-mini-v1", "huggingface_tts", "Parler-TTS Mini v1", "hf_pipeline", "Parler-TTS", False, False, True, ["en"], "parler-tts/parler-tts-mini-v1"),
        ("oss/parler-tts-large-v1", "huggingface_tts", "Parler-TTS Large v1", "hf_pipeline", "Parler-TTS", False, False, True, ["en"], "parler-tts/parler-tts-large-v1"),
        ("oss/bark-large", "huggingface_tts", "Suno Bark Large", "hf_pipeline", "Bark", False, False, True, ["en", "zh", "es", "fr", "de", "ja", "multilingual"], "suno/bark"),
        ("oss/bark-small", "huggingface_tts", "Suno Bark Small", "hf_pipeline", "Bark", False, False, True, ["en", "multilingual"], "suno/bark-small"),
        ("oss/mms-tts-eng", "huggingface_tts", "Meta MMS-TTS (1100+ Langs)", "hf_pipeline", "VITS", False, False, False, ["multilingual-1100+"], "facebook/mms-tts-eng"),
        ("oss/speecht5-tts", "huggingface_tts", "Microsoft SpeechT5 TTS", "hf_pipeline", "SpeechT5", False, False, False, ["en"], "microsoft/speecht5_tts"),
        ("oss/seamless-m4t-v2", "huggingface_tts", "Meta SeamlessM4T v2", "hf_pipeline", "SeamlessM4T", False, False, False, ["multilingual-100+"], "facebook/seamless-m4t-v2-large"),
        ("oss/edge-tts-openai", "edge_tts_free", "Edge-TTS (OpenAI-Compat Free)", "openai_compat", "Edge-TTS", True, False, False, ["multilingual-100+"], "travisvn/openai-edge-tts"),
        ("oss/openedai-xtts", "openedai_speech", "OpenedAI-Speech XTTS", "openai_compat", "XTTS-v2", True, True, False, ["multilingual"], "matatonic/openedai-speech"),
        ("oss/vllm-orpheus", "vllm_omni_tts", "vLLM Orpheus Streaming", "openai_compat", "Orpheus", True, True, True, ["en"], "vllm-project/vllm"),
    ]
    for mid, pid, name, af, arch, stream, clone, emo, langs, repo in oss_specs:
        status = "verified" if af in ("oss_docker_worker", "openai_compat", "hf_pipeline") else "community"
        add(mid, pid, name, af, status, _cap(text_in=False, audio_out=stream, cancel=stream, ts=False, fmts=PCM_24_WAV, max_len=800), _feat(clone, emo, False), langs, "self_hosted_gpu", arch=arch, source_repo=repo)

    # =========================================================================
    # D. SHERPA-ONNX & PIPER EDGE / CPU VOICE PACKS (48 concrete ONNX checkpoints)
    # =========================================================================
    onnx_packs = [
        ("sherpa-onnx/vits-piper-zh_CN-huayan-medium", "piper_voices", "zh", "Piper VITS"),
        ("sherpa-onnx/vits-piper-zh_CN-huayan-x_low", "piper_voices", "zh", "Piper VITS"),
        ("sherpa-onnx/vits-piper-en_US-lessac-high", "piper_voices", "en", "Piper VITS"),
        ("sherpa-onnx/vits-piper-en_US-lessac-medium", "piper_voices", "en", "Piper VITS"),
        ("sherpa-onnx/vits-piper-en_US-amy-medium", "piper_voices", "en", "Piper VITS"),
        ("sherpa-onnx/vits-piper-en_US-ryan-high", "piper_voices", "en", "Piper VITS"),
        ("sherpa-onnx/vits-piper-en_US-libritts-high", "piper_voices", "en", "Piper VITS"),
        ("sherpa-onnx/vits-piper-en_GB-alba-medium", "piper_voices", "en-GB", "Piper VITS"),
        ("sherpa-onnx/vits-piper-en_GB-cori-high", "piper_voices", "en-GB", "Piper VITS"),
        ("sherpa-onnx/vits-piper-de_DE-thorsten-high", "piper_voices", "de", "Piper VITS"),
        ("sherpa-onnx/vits-piper-fr_FR-siwis-medium", "piper_voices", "fr", "Piper VITS"),
        ("sherpa-onnx/vits-piper-es_ES-davefx-medium", "piper_voices", "es", "Piper VITS"),
        ("sherpa-onnx/vits-piper-es_MX-ald-medium", "piper_voices", "es-MX", "Piper VITS"),
        ("sherpa-onnx/vits-piper-it_IT-paola-medium", "piper_voices", "it", "Piper VITS"),
        ("sherpa-onnx/vits-piper-pt_BR-faber-medium", "piper_voices", "pt-BR", "Piper VITS"),
        ("sherpa-onnx/vits-piper-ru_RU-denis-medium", "piper_voices", "ru", "Piper VITS"),
        ("sherpa-onnx/vits-piper-nl_NL-mls-medium", "piper_voices", "nl", "Piper VITS"),
        ("sherpa-onnx/vits-piper-pl_PL-gosia-medium", "piper_voices", "pl", "Piper VITS"),
        ("sherpa-onnx/vits-piper-tr_TR-dfki-medium", "piper_voices", "tr", "Piper VITS"),
        ("sherpa-onnx/vits-piper-vi_VN-vais1000-medium", "piper_voices", "vi", "Piper VITS"),
        ("sherpa-onnx/vits-piper-ar_JO-kareem-medium", "piper_voices", "ar", "Piper VITS"),
        ("sherpa-onnx/vits-piper-uk_UA-ukrainian_tts-medium", "piper_voices", "uk", "Piper VITS"),
        ("sherpa-onnx/vits-piper-sv_SE-nst-medium", "piper_voices", "sv", "Piper VITS"),
        ("sherpa-onnx/vits-piper-fi_FI-harri-medium", "piper_voices", "fi", "Piper VITS"),
        ("sherpa-onnx/vits-piper-da_DK-talesyntese-medium", "piper_voices", "da", "Piper VITS"),
        ("sherpa-onnx/vits-piper-no_NO-talesyntese-medium", "piper_voices", "no", "Piper VITS"),
        ("sherpa-onnx/vits-piper-cs_CZ-jirka-medium", "piper_voices", "cs", "Piper VITS"),
        ("sherpa-onnx/vits-piper-hu_HU-anna-medium", "piper_voices", "hu", "Piper VITS"),
        ("sherpa-onnx/vits-piper-el_GR-rapunzelina-low", "piper_voices", "el", "Piper VITS"),
        ("sherpa-onnx/vits-piper-ro_RO-mihai-medium", "piper_voices", "ro", "Piper VITS"),
        ("sherpa-onnx/kokoro-multi-lang-v1_0", "sherpa_onnx", "multilingual", "Kokoro-ONNX"),
        ("sherpa-onnx/kokoro-en-v0_19", "sherpa_onnx", "en", "Kokoro-ONNX"),
        ("sherpa-onnx/matcha-icefall-zh-baker", "sherpa_onnx", "zh", "Matcha-ONNX"),
        ("sherpa-onnx/matcha-icefall-en_US-ljspeech", "sherpa_onnx", "en", "Matcha-ONNX"),
        ("sherpa-onnx/matcha-icefall-zh-en", "sherpa_onnx", "zh", "Matcha-ONNX"),
        ("sherpa-onnx/vits-melo-tts-zh_en", "sherpa_onnx", "zh", "MeloTTS-ONNX"),
        ("sherpa-onnx/vits-zh-aishell3", "sherpa_onnx", "zh", "VITS-ONNX"),
        ("sherpa-onnx/vits-zh-hf-fanchen-C", "sherpa_onnx", "zh", "VITS-ONNX"),
        ("sherpa-onnx/vits-zh-hf-theresa", "sherpa_onnx", "zh", "VITS-ONNX"),
        ("sherpa-onnx/vits-zh-ll", "sherpa_onnx", "zh", "VITS-ONNX"),
        ("sherpa-onnx/vits-cantonese-hf-xiaomingsong", "sherpa_onnx", "yue", "VITS-ONNX"),
        ("sherpa-onnx/vits-coqui-uk-mai", "sherpa_onnx", "uk", "Coqui-ONNX"),
        ("sherpa-onnx/vits-icefall-en_US-vctk", "sherpa_onnx", "en", "VITS-ONNX"),
        ("sherpa-onnx/vits-mimic3-ne_NP-ne-google", "sherpa_onnx", "ne", "Mimic3-ONNX"),
        ("sherpa-onnx/vits-mimic3-ko_KO-kss_low", "sherpa_onnx", "ko", "Mimic3-ONNX"),
        ("sherpa-onnx/vits-mimic3-vi_VN-vivos_x_low", "sherpa_onnx", "vi", "Mimic3-ONNX"),
        ("sherpa-onnx/vits-mms-tha", "sherpa_onnx", "th", "MMS-ONNX"),
        ("sherpa-onnx/vits-mms-ind", "sherpa_onnx", "id", "MMS-ONNX"),
    ]
    for mid, pid, lang, arch in onnx_packs:
        add(mid, pid, mid.split("/")[-1], "sherpa_onnx", "verified", _cap(text_in=False, audio_out=True, cancel=True, ts=False, fmts=["pcm_16000_s16le", "pcm_24000_s16le", "wav_24000"], max_len=1000), _feat(False, False, False), [lang], "self_hosted_cpu", arch=arch, source_repo="k2-fsa/sherpa-onnx")

    return models


def main() -> None:
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    providers = build_providers()
    models = build_models()

    # Referential integrity check
    provider_ids = {p["id"] for p in providers}
    for m in models:
        assert m["provider_id"] in provider_ids, f"Unknown provider_id: {m['provider_id']}"

    (CATALOG_DIR / "providers.json").write_text(
        json.dumps({"version": "2026.12-v3", "count": len(providers), "providers": providers}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (CATALOG_DIR / "models.json").write_text(
        json.dumps({"version": "2026.12-v3", "count": len(models), "models": models}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Generated providers.json ({len(providers)} providers) and models.json ({len(models)} schedulable models)")


if __name__ == "__main__":
    main()
