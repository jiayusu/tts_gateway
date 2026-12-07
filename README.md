# Unified Duplex Streaming TTS Gateway (`tts_gateway` v3.1)

全网 TTS 聚合网关与双层目录架构：**文本增量进，音频帧持续出**，将“全网目录覆盖”与“适配器代码维护”彻底解耦，并具备生产级流式传输、韧性与可观测性。

## 核心架构特性（v3.1）

1. **真流式 ASGI 网关服务（`tts_gateway/server.py`）**：
   - 基于 **FastAPI + Uvicorn**，提供 OpenAI 兼容的 `POST /v1/audio/speech`（Chunked `StreamingResponse`，零全量缓冲）与全双工 `WS /v1/audio/speech/ws`（增量文本进、二进制音频帧与词级时间戳出、支持 `cancel` 实时打断）。
   - 内置 **流式 FFmpeg 管道**（`AudioTranscoder.transcode_stream`）、多段 WAV Header 自动剥离、客户端断连自动取消。
   - 安全与运维端点：Bearer Token 鉴权、令牌桶限流（429）、请求体大小防 DoS（413）、`/v1/tts/registry`（v3 双层目录查询）、`/healthz`、`/readyz`、`/metrics`（Prometheus）。
2. **双层目录拆分（`tts_gateway/catalog/`）**：
   - `providers.json`：**70 家**厂商/平台/开源生态源头。
   - `models.json`：**211 个**可调度具体模型与 ONNX 权重，标注 `adapter_family` 与 `integration_status`。
3. **协议族复用与本地开源运行时（`tts_gateway/adapters/` & `providers/`）**：
   - 商业全双工协议：ElevenLabs、Cartesia Sonic、火山引擎豆包（v3 二进制帧协议）、阿里百炼 CosyVoice（含 `task-started` 握手与词级时间戳解析）。
   - 分段流式 & 批量：OpenAI、Azure Speech（XML 安全转义防 SSML 注入）、MiniMax SSE、Fish Audio、Google Cloud、OpenAICompatAdapter（20+ 兼容厂商），全部复用事件循环感知的 `httpx.AsyncClient` 连接池。
   - 本地开源模型：`SherpaOnnxAdapter`、`HuggingFacePipelineAdapter`（线程安全模型常驻缓存 + float32→PCM16 重采样）及隔离 Docker Worker 模板（含并发信号量保护）。
4. **生产级并发、韧性与可观测性**：
   - 有界队列背压、分段预取子任务完整生命周期取消、单段超时控制、按异常类型精准降级。
   - `CircuitBreakerPolicy`（每厂商 `CLOSED -> OPEN -> HALF_OPEN` 熔断器）与 `PrometheusMetricsObserver`（TTFA / 吞吐 / 降级率直方图与计数器）。

## 快速运行

```bash
# 安装依赖（可编辑模式）
pip install -e ".[dev]"

# 运行全部单元测试与集成测试
python -m unittest discover -s tests -v

# 在联网环境一键拉取 Hugging Face Top 300 + Piper Voices 并无损合并入目录
python scripts/harvest_catalog.py --live --hf-limit 300 --write
```
