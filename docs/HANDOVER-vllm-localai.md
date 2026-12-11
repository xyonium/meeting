# 交接：LocalAI + Qwen3-ASR vLLM 单后端双模式

> 目的：新 session 直接从这里继续，不要再走“独立 vLLM 服务”或“每个 partial 调 batch”。
> 目标是把 **一个 vLLM 后端挂到 LocalAI 管理**，同一份模型同时服务 **batch 转写** 和 **实时流式转写**。

## 1. 已确认的事实

### 1.1 当前 LocalAI 后端不是流式的

- 现有模型卡：`/models/qwen3-asr-batched.yaml`
  - `backend: qwen-asr-batched`
  - 基于 `localai-asr-backend/backend.py` 的 **gRPC** 后端
  - 加载方式：`Qwen3ASRModel.from_pretrained(...)`，即 **Transformers 后端**
  - 因此 `init_streaming_state` / `streaming_transcribe` 会直接报错：
    `Streaming ASR is supported only for vLLM backend`
- 不要再用 `/v1/audio/transcriptions` 每 0.8 秒调一次来做“实时”；这会把 30 秒音频拖到 60 秒。

### 1.2 Qwen3-ASR 的实时模式确实存在，但只在 vLLM

`qwen_asr` 包（0.0.6）有：

```python
state = model.init_streaming_state(
    language="Chinese",
    chunk_size_sec=2.0,
    unfixed_chunk_num=2,
    unfixed_token_num=5,
)
model.streaming_transcribe(pcm16k, state)   # state.text 累积更新
model.finish_streaming_transcribe(state)
```

条件：

- `Qwen3ASRModel.LLM(...)`（vLLM backend），不是 `from_pretrained`；
- 依赖 `vllm==0.14.0`；
- 流式不支持 batch，不支持时间戳；
- `streaming_transcribe` 每次会把当前 state 里已累积的音频重新喂一遍，所以**必须按 VAD 段建 state、段结束 finish**，不要一条流从头用到尾。

### 1.3 V100 实测结果

官方镜像：`qwenllm/qwen3-asr:latest`
（拉取 digest：`sha256:fb75b775f089e06e5a1aaebffd421e37505cc630d50c86d889d95ffa45a7e16a`）

加载参数：

```python
Qwen3ASRModel.LLM(
    model="/models/qwen3-asr-1.7b",
    gpu_memory_utilization=0.35,
    max_model_len=8192,
    max_new_tokens=32,
    enforce_eager=True,
)
```

结果（30 秒会议音频，2 秒 chunk，15 次调用）：

| 指标 | 结果 |
|---|---|
| 模型加载 | 35.6 s |
| 首次 call（冷启动） | 10.82 s |
| 后续每次 | 0.54–1.02 s，稳态约 **0.7 s** |
| 总计算（含冷启动） | 约 21 s |
| 相对 30 s 音频 | 快于实时 |
| 权重 | 3.87 GiB |
| KV cache（0.35 / 8192） | 3.59 GiB，33,632 tokens，4.11x 并发 |
| 注意力后端 | V100 无 FA2，回退 `TRITON_ATTN` / `TORCH_SDPA`，可跑 |

结论：**V100 可以跑 vLLM streaming**；首次冷启动 10.8 s，服务启动时用 2 s 静音预热即可。

### 1.4 KV cache 为什么大，是否有必要

`3.59 GiB` 不是必须的，是 vLLM 按下面两个参数预留的：

- `gpu_memory_utilization=0.35`：给整个 vLLM 进程预留 11.2 GiB；
- `max_model_len=8192`：按 8192 token/请求、4.11 路并发算出的 KV 上限。

我们实际只需要：

- 实时：1 路/ track，VAD 段 8–10 秒；
- batch：60 秒一块，1–2 路并发。

建议新 session 先按这组压：

```yaml
gpu_memory_utilization: 0.20–0.24
max_model_len: 4096
max_num_seqs: 1–2
max_num_batched_tokens: 4096
enable_prefix_caching: false
enforce_eager: true
```

预期：权重 3.87 GiB + KV 约 0.4–0.9 GiB + encoder/overhead，总 5–6 GiB；比 11 GiB 省一半。  
如果只做 streaming，`max_model_len=2048`、`max_num_seqs=1` 还可以更低。

注意：vLLM 的 KV 是**预分配/保留**，不是全程用满；共享 GPU 上要按预留算。`max_model_len=65536` 默认值会直接 OOM（第一次实测就是 7 GiB KV 只拿到 2 GiB 可用而失败）。

## 2. 推荐架构：一个 LocalAI 后端，两个入口

```text
LocalAI
  └── model card: qwen3-asr-vllm
        backend: qwen-asr-vllm (gRPC + WebSocket sidecar)
        └── Qwen3ASRModel.LLM(...) 一份模型
              ├── gRPC AudioTranscription  ← LocalAI /v1/audio/transcriptions（batch）
              └── WebSocket /vosk          ← live_transcription ExApp（streaming）
```

### 2.1 batch 和实时怎么区分

- **batch**：走 LocalAI 现有 HTTP `POST /v1/audio/transcriptions` → gRPC `AudioTranscription`；
- **实时**：走 WebSocket `ws://<backend>:2703/vosk`，Vosk 协议；
- **不是**在同一个 HTTP 请求里加 `mode` 参数。流式需要长连接、每 track 一个 state，用 WebSocket 最自然。
- 如果一定要单 HTTP 入口，可以加 `mode=stream` + chunked body，但不推荐；LocalAI 的 gRPC 音频接口本身是文件级 batch。

### 2.2 一个模型够不够

够。Qwen3-ASR 的 vLLM 后端同时支持 `transcribe`（offline）和 `streaming_transcribe`；同一份权重、同一个 engine。  
**不需要默认双载。** 只有一种情况才双载：vLLM 的 batch 质量/吞吐明显不如现在 Transformers 的 `qwen3-asr-batched`；那时保留两张卡：

- `qwen3-asr-vllm`（streaming + 可选 batch）
- `qwen3-asr-batched`（Transformers 高精 batch）

### 2.3 后端代码要改什么

入口文件：`localai-asr-backend/backend.py`（gRPC）

1. `LoadModel` 增加选项 `backend:vllm`：
   - 走 `Qwen3ASRModel.LLM(...)`，把 `gpu_memory_utilization`、`max_model_len`、`max_num_seqs`、`max_new_tokens`、`enforce_eager` 从 `request.Options` 解析；
   - 加载后启动一个 WebSocket sidecar（`websockets`/`aiohttp`），监听 `stream_port`（默认 2703）；
2. `AudioTranscription`：
   - 保留现有静音切块逻辑；
   - 调 `model.transcribe(...)`（vLLM offline），返回 `text`/`segments`；
   - 需要实测 vLLM batch 的吞吐/质量，和当前 `_Batcher` 对比；
3. WebSocket `/vosk`：
   - 每连接一个 `init_streaming_state`；
   - 收 48k s16 PCM → 16k；
   - 每 0.5–1 s 调 `streaming_transcribe`，把 `state.text` 作为 `{"partial": ...}`；
   - VAD 段结束（≤8–10 s）调 `finish_streaming_transcribe`，发 `{"text": ...}`，重建 state；
   - 支持 `{"config":{"sample_rate":48000,"language":"zh"}}`、`{"eof":1}`、`{"reset":1}`；
   - 可选：final 段再走 batch 模型修正；轨内 diarization（CAM++）输出 `[S1]/[S2]`。
4. 模型卡示例（新 session 按实际 backend 名称调整）：

```yaml
backend: qwen-asr-vllm
name: qwen3-asr-vllm
known_usecases:
  - transcript
parameters:
  model: Qwen/Qwen3-ASR-1.7B
options:
  - backend:vllm
  - gpu_memory_utilization:0.22
  - max_model_len:4096
  - max_num_seqs:2
  - max_new_tokens:1024
  - enforce_eager:true
  - stream_port:2703
```

### 2.4 LocalAI 管理的两个关键未知

1. **自定义端口**：LocalAI 后端是容器/进程，`stream_port` 需要能被 ExApp 访问；LocalAI 是否暴露自定义端口，需确认。可能需要：
   - 后端容器固定端口 + Docker network 直连；或
   - LocalAI 的 WebSocket 代理（如果支持）；或
   - 单独一个极薄的 Vosk 适配器容器，连后端 WebSocket；但模型仍由 LocalAI 管理。
2. **gRPC 与 WebSocket 并发**：同一个 vLLM engine 同时跑 batch 和 streaming，qwen-asr 的 `streaming_transcribe` 是同步调用；需要锁/线程池/async 包装，实测并发下是否排队、是否 OOM。

## 3. 与更大架构的衔接

- ExApp：fork `live_transcription`，保留 HPB/WebRTC/按 track 音频/Talk 字幕/翻译；
  - `LT_DISABLE_INTERNAL_VOSK=true`
  - `LT_VOSK_SERVER_URL=ws://<localai-backend>:2703/vosk`
- 会后：薄 Nextcloud PHP/Vue app，按用户权限读 Talk 录音（owner 的 `/Talk/{roomToken}/`，或 `share-chat` 后房间成员），流式传 meeting 服务 `/v1/meeting/transcribe`，写用户目录/共享回 Talk；不要恢复 `meeting-bot`。
- 轨内 diarization：同一 track 多人（会议室麦克风）用 CAM++ 在线聚类，输出 S1/S2；会后用完整录音做高精 diarization + 声纹/实名融合。
- 2 分钟滚动纪要：fork ExApp 的 transcript 队列 + 4B 模型；Talk 侧边抽屉或 Thread（产品未定）。

## 4. 测试命令（供复现）

官方镜像和测试音频已清理；需要时重新拉：

```bash
docker pull qwenllm/qwen3-asr:latest
```

探针代码（核心）：

```python
model = Qwen3ASRModel.LLM(
    model="/models/qwen3-asr-1.7b",
    gpu_memory_utilization=0.35,
    max_model_len=8192,
    max_new_tokens=32,
    enforce_eager=True,
)
state = model.init_streaming_state(language="Chinese", chunk_size_sec=2.0)
for chunk in chunks_16k:
    model.streaming_transcribe(chunk, state)
    print(state.text)
model.finish_streaming_transcribe(state)
```

模型路径（宿主机）：

```text
/home/eli/models/.artifacts/huggingface/ebb8e91d7e9b0e8da4bda023959000f70685cbf10d95d300af54cab8cd477a19/snapshot
```

## 5. 已清理 / 未清理

已清理：

- 测试容器 `meeting-vosk-spike`
- 远端 `/home/eli/meeting-spike`（测试代码、16k/48k 测试音频、探针）
- 本地 worktree `/home/eli/ai-tool/spike-vosk-adapter` 及其分支
- `qwenllm/qwen3-asr:latest` 测试镜像（14 GB）
- `/tmp` 下的探针、inspect、RMS 临时脚本
- Nextcloud 里之前上传的 `Talk/asr-test.wav`

未清理（需要确认后再动）：

- Nextcloud 测试目录：`/会议纪要测试`、`/测试部门`、`/测试部门2`
- Talk 测试房间「会议纪要测试」（token `9bcrcv4n`）及测试消息
- `meeting-bot` 账号与旧归档原型（已不是生产方向）

## 6. 新 session 建议顺序

1. 先确认 LocalAI 自定义 backends 的安装/端口/模型卡流程；
2. 做一个最小 `qwen-asr-vllm` gRPC 后端，只加 `LoadModel` + `AudioTranscription`（vLLM batch），和现有 `qwen3-asr-batched` 对比 10 分钟音频的耗时/文本；
3. 同后端加 WebSocket `/vosk`，用 30 秒 2 秒 chunk 复测；目标：稳态 <1 s/2 s，首包 <3 s（预热后）；
4. 调 KV：`max_model_len=4096`、`max_num_seqs=2`、`gpu_memory_utilization=0.22`，记录实际显存；
5. 接 ExApp，做一场真实 Talk 通话；再开会后 app / diarization / 滚动纪要。

## 7. 不要做的事

- 不要再用 `/v1/audio/transcriptions` 逐 partial 调 Qwen3；
- 不要把 `max_model_len` 留在 65536；
- 不要默认 `gpu_memory_utilization=0.9`；
- 不要让 `streaming_transcribe` 的 state 跨整个会议不 reset；
- 不要为 streaming 单独再起一个“独立 vLLM 服务”，除非 LocalAI 端口/生命周期确认不可行；
- 不要恢复 `meeting-bot` 做文件权限。
