# Unified Duplex Streaming TTS Gateway (`tts_gateway` v3)

全网 TTS 聚合网关与双层目录架构：**文本增量进，音频帧持续出**，将“全网目录覆盖”与“适配器代码维护”彻底解耦。

## 核心架构升级（v3）

1. **双层目录拆分（`tts_gateway/catalog/`）**：
   - `providers.json`：**70 家**厂商/平台/开源生态源头（海外 AI 原生与细分垂直 28 家、国内大模型与老牌语音 14 家、公有云 6 家、通用大模型 4 家、云端托管推理平台 8 家、开源生态与端侧源头 10 个）。
   - `models.json`：**211 个**可调度具体模型与 ONNX 权重（多代商业模型 + 托管推理模型 + 52 个主流开源架构 + 48 个 Sherpa-ONNX / Piper 多语种端侧权重），每条均标注 `adapter_family` 与 `integration_status`（`verified` / `config_only` / `community` / `planned`）。
2. **协议族与运行时复用适配器（`tts_gateway/adapters/`）**：
   - `OpenAICompatAdapter`：1 个配置驱动类直接纳管 OpenAI、硅基流动、无问芯穹、DeepInfra、Together、StepFun、智谱、Groq、Kokoro-FastAPI、Edge-TTS-OpenAI、vLLM 等 20+ 兼容服务。
   - `SherpaOnnxAdapter`：1 个运行时类纳管数百个 Piper / Kokoro / Matcha / MeloTTS / VITS ONNX 端侧权重。
   - `HuggingFacePipelineAdapter`：1 个运行时类纳管 Parler-TTS / Bark / MMS-TTS / SpeechT5 等 HF Checkpoint。
   - `AdapterFactory`：根据 `CatalogRegistry` 中的 `(provider, model)` 自动实例化对应协议族。
3. **程序化全网采集管道（`scripts/harvest_catalog.py`）**：
   - 支持直接拉取 Hugging Face API（`pipeline_tag=text-to-speech`）与 Piper 官方 `voices.json`，以无损合并方式将 500–1000+ 权重写入 `models.json`（保留所有 `verified` 手工精调条目）。

## 快速运行

```bash
# 运行全部 19 项沙箱单元测试与集成测试
python3 -m unittest discover -s tests -v

# 在联网环境一键拉取 Hugging Face Top 300 + Piper Voices 并无损合并入目录
python3 scripts/harvest_catalog.py --live --hf-limit 300 --write
```
