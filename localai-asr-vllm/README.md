# qwen-asr-vllm：Qwen3-ASR 的 LocalAI 统一后端

一个后端镜像、两个模型卡，同时提供：

- **batch**：`POST /v1/audio/transcriptions`，60 秒静音切块 + 4 路批处理 + 按需 forced aligner 时间戳；
- **live**：WebSocket `/vosk`，2 秒 chunk、每连接一个 streaming state，供 `live_transcription` ExApp 使用。

设计细节见 [DESIGN.md](DESIGN.md)。

## 为什么是两个引擎

qwen-asr 0.0.6 的 `streaming_transcribe()` 内部是同步的 `vllm.LLM.generate()`；vLLM 0.14 没有可直接使用的优先级调度。若 batch 与 live 共用一个引擎，8 路 batch 会把 2 秒的实时 chunk 堵住。

因此本后端把 batch 放在主进程、live 放在独立的 `live_worker.py` 子进程（两张卡各一个引擎）：

| 引擎 | 用途 | 关键参数（默认） |
| :--- | :--- | :--- |
| batch | gRPC `AudioTranscription` / `Stream` | 4096 ctx、4 seqs、4-way batch、`gpu_memory_utilization=0.26` |
| live | WebSocket `/vosk` | 2048 ctx、1 seq、2s chunk、`gpu_memory_utilization=0.20` |

两个引擎已实测可在同一进程、同一张 V100 上共存（`BOTH_OK`）；但生产上 batch 已占满一张卡，live 挤不进去，所以最终采用**独立 worker 进程 + 第二张卡**：batch 卡加载约 9 GiB、90 分钟高水位约 15 GiB（4 seq）；live 卡约 6 GiB。

## 实测（V100，2026-12-12，最终 4-seq 配置）

同一段 10 分钟会议音频（10×60s，silence split），与当前生产后端 `qwen3-asr-batched` 对比：

| 场景 | 当前 `qwen3-asr-batched` | 本后端（4 seq） |
|---|---|---|
| 10 分钟（meeting fast，无时间戳） | 26.5s / 2574 字 | **27.4s / 2633 字**（30s 冷 9.8s） |
| 10 分钟（main，带 aligner/时间戳） | 26.5s / 2574 字 | **29.1s / 2633 字 / 209 段** |
| 90 分钟长音频（main，4 seq） | 约 238.5s（9×26.5 估算） | **203.4s / 23813 字 / 1875 段** |
| 2 并发 × 60s | — | 14.8s |
| 30s M4A（ffmpeg 回退） | — | 11.5s / 147 字 / 12 段 |
| live | — | 首包冷 6.5s，稳态 **0.4–0.7s** |

### 并发/显存取舍（同一 90 分钟音频）

| batch 配置 | 10 分钟 | 90 分钟 | 90 分钟峰值显存 | 说明 |
|---|---:|---:|---:|---|
| 2 seq / 2 in-flight | 38.1s | 未测 | ~11.0 GiB（10min） | 省显存，但比当前后端慢 |
| **4 seq / 4 in-flight（当前）** | **29.1s** | **203.4s** | **14.9 GiB** | 内存/速度平衡 |
| 8 seq / 8 in-flight | 15.9s | 130.6s | 21.7 GiB | 速度优先，需 batch 卡 ≥22 GiB 空闲 |

- **8 并发不是必须**；2 seq 省不了多少（10min 约 11.0 vs 4 seq 12.0），但 10min 慢到 38.1s，比当前 26.5s 还慢。4 seq 是推荐默认：10min 略慢 10%，90min 反而快 15%，显存 15 GiB。
- 2 并发/4 并发是**引擎的 batch 并发**（`batch_max_num_seqs`/`batch_max_inference_batch_size`）；不是 app 的 `LOCALAI_ASR_CONCURRENCY`。app 设 8 但引擎 4，只会排队，不会增加显存。
- 生产拆成两张模型卡：
  - **`qwen3-asr-vllm-fast`**：`forced_aligner` 不加载、`live_mode=off`，meeting-ui 用；batch 约 **6.8 GiB**，无 aligner/无 live。
  - **`qwen3-asr-vllm`**：完整模型；aligner 在第一个真正需要时间戳的请求时才懒加载，2703 live 由它提供。
- 模型加载：fast 约 30–40s；main 无 aligner 约 30–40s，首个时间戳请求再加载 aligner（约 +3–5s，常驻约 +3 GiB）。

### 显存（fast + main 双模型卡，4-seq）

| 阶段 | batch 卡 | live 卡 | 说明 |
|---|---:|---:|---|
| fast（meeting，无 aligner/live） | **6.8–9.3 GiB** | — | 仅 batch，10min 后 9.3 GiB |
| main（batch，无 aligner） | **6.8–7.1 GiB** | — | aligner 懒加载前 |
| main（首个时间戳后） | **7.1 GiB + 约 3 GiB aligner** | — | 常驻到 Free |
| main live worker | — | **7.2 GiB** | 2703 |
| **fast + main 同时加载** | 合计约 **21.1 GiB / 3 卡** | | meeting 只用 fast；main 只给时间戳/live |

- 8-seq 配置的 90 分钟峰值为 21.7 GiB（父 4.28 + EngineCore 17.44），需要 ≥22 GiB 空闲；这也是把默认改为 4 seq 的原因。
- `gpu_memory_utilization=0.26` **不是硬上限**：vLLM 的 KV/encoder/激活 + PyTorch reserved 会到 12–15 GiB（4 seq）；是稳定高水位，不是持续泄漏（连续请求不继续增长，Free 后归零）。
- 镜像 11.4 GB 只是 CUDA/torch/vLLM 运行时；模型 4.4 GB 在 `/models`，FP16，没有量化。

## 构建

```bash
docker build -t ghcr.io/<org>/qwen-asr-vllm-backend:latest .
docker push ghcr.io/<org>/qwen-asr-vllm-backend:latest
```

Dockerfile 是两阶段构建：

- `python:3.12-slim` builder：有正常的 libc/loader，能把官方便携 venv 跑起来、装 vLLM；
- `scratch` final：只带 `python/`、`venv/`、`common/`、后端代码，和官方 backend 镜像一样由 LocalAI 解包到 `/backends/<name>` 后运行。

**最终镜像不能在 `docker run` 里直接跑**（没有 `/lib64`/`/usr`，这些由 LocalAI runtime 提供）；`install.sh` 用 `docker export` 解包，这是正常的。

基础镜像是 LocalAI 官方 `cuda12-qwen-asr` 后端（固定 digest），它已经提供 `python/`、`venv/`、`grpc`、`backend_pb2`、`common/` 和 `qwen-asr 0.0.6`。Dockerfile 只做三件事：

1. 把 torch 2.5.1+cu121 换成 vLLM 0.14.0 所需的 **torch 2.9.1+cu128**，并装 `vllm==0.14.0`；
2. 加入静态 `ffmpeg`（M4A/AAC）；
3. 覆盖我们的 `backend.py` / 引擎 / WS 代码，并在构建期断言 V100 `sm_70` 与版本。

**不要**把 base 换成 `qwenllm/qwen3-asr`：那是完整 Ubuntu rootfs，不是 LocalAI 的 backend 目录布局，解包后 `/usr/bin/python3` 会落到 LocalAI 容器而不是后端目录。

## 安装到 LocalAI

```bash
./install.sh
# 或
IMAGE=ghcr.io/xyonium/meeting-asr-vllm-backend:main ./install.sh
```

脚本会：

1. 拉镜像；
2. 停掉旧模型 `qwen3-asr-vllm`（如果已加载）；
3. 把镜像 rootfs 解到 `/backends/qwen-asr-vllm`；
4. 复制模型卡到 `/models/qwen3-asr-vllm.yaml`；
5. 重启 LocalAI，调用 `/backend/load` 验证。

旧的 `qwen3-asr-batched` 后端/模型卡不动，随时可以切回。

## 模型卡

- [qwen3-asr-vllm.yaml](qwen3-asr-vllm.yaml)：完整时间戳 + live；aligner 懒加载。
- [qwen3-asr-vllm-fast.yaml](qwen3-asr-vllm-fast.yaml)：meeting 专用，无 aligner、`live_mode=off`，显存最低。

关键 options（main）：

```yaml
- gpu:auto
- live_gpu:auto
- live_mode:preload          # preload | lazy | off
- batch_gpu_memory_utilization:0.26
- batch_max_model_len:4096
- batch_max_num_seqs:4
- batch_max_new_tokens:1024
- batch_max_inference_batch_size:4
- batch_vllm_max_num_batched_tokens:4096
- live_gpu_memory_utilization:0.20
- live_max_model_len:2048
- live_max_num_seqs:1
- live_max_new_tokens:128
- live_chunk_size_sec:2.0
- live_worker_port:2710
- live_vllm_max_num_batched_tokens:2048
- forced_aligner:Qwen/Qwen3-ForcedAligner-0.6B
- stream_port:2703
```

- `live_mode:off`：只加载 batch，省 live 卡约 6 GiB；`lazy`：首个 WS 连接才加载 live（首连等待约 30–60s）；`preload` 默认。
- `batch_vllm_*` / `live_vllm_*` 会去掉前缀后原样传给 `vllm.LLM`（如 `max_num_batched_tokens`、`enable_sleep_mode`）。
- 旧 `QWEN_ASR_CHUNK_SEC` / `QWEN_ASR_CHUNK_SEARCH_SEC` / `QWEN_ASR_CHUNK_MIN_SEC` 环境变量仍可用，也可用同名 option 覆盖。
```

`gpu:auto` 会在 `import vllm` 之前为 batch 选 free 最大且 ≥16 GiB 的卡，再为 live 选另一张 ≥7 GiB 的卡；`gpu:1` 只固定 batch 卡；live worker 有独立的 `CUDA_VISIBLE_DEVICES`。

## WebSocket `/vosk`

LocalAI 容器需要发布端口，例如 compose：

```yaml
ports:
  - "2703:2703"
```

ExApp：

```bash
LT_DISABLE_INTERNAL_VOSK=true
LT_VOSK_SERVER_URL=ws://<gpu-host>:2703/vosk
```

协议：

```json
{"config": {"sample_rate": 48000, "language": "zh"}}
```

随后发二进制 s16le PCM；服务端回：

```json
{"partial": "累积文本"}
{"text": "本段最终文本"}
```

`{"eof":1}` / `{"reset":1}` 控制收尾与重置。Vosk 无鉴权，只开内网/防火墙白名单。

## 测试

```bash
python -m pytest -q tests/
python -m py_compile backend.py audio_utils.py config.py engine_base.py batch_engine.py live_engine.py ws_vosk.py
```

GPU 集成测试（构建后）：

```bash
# batch 10 分钟
curl -F "file=@/tmp/clip600.wav" -F "model=qwen3-asr-vllm" \
     -F "language=zh" -F "response_format=json" \
     http://127.0.0.1:8080/v1/audio/transcriptions

# 时间戳
curl -F "file=@/tmp/clip30.wav" -F "model=qwen3-asr-vllm" -F "language=zh" \
     -F "response_format=verbose_json" -F "timestamp_granularities[]=segment" \
     http://127.0.0.1:8080/v1/audio/transcriptions
```

通过标准见 [DESIGN.md §10](DESIGN.md#10-测试计划)。

## 回滚

- 不切换生产模型卡，旧 `qwen3-asr-batched` 一直在；
- 新卡验证不通过：删 `qwen3-asr-vllm` 模型卡，或把客户端 model 改回 `qwen3-asr-batched`；
- 后端目录可以保留，不影响旧后端。

## 已知问题

- live 首包冷启动 6–7s（第一次 `streaming_transcribe`）；稳态 0.4–0.7s。可加静音 warmup，未默认开启。
- batch 长音频高水位 18–22 GiB，`gpu_memory_utilization` 不封顶激活/allocator；选卡时按 22 GiB 余量规划，不要按加载时的 9 GiB。
- `meeting-ui` 已切到 `LOCALAI_ASR_MODEL=qwen3-asr-vllm-fast` / `LOCALAI_ASR_CONCURRENCY=4`；2703 已发布。
- main 的 aligner 只在请求带时间戳（或 `batch_timestamps:always`）时加载；meeting fast 不加载。
- Arcane 的 `meeting` 项目不是 GitOps-managed（`gitops_managed_by=null`），本次是直接改 project compose 并用 `docker compose -p meeting` 重建；以后 Arcane 若重新导入/覆盖，需要再同步这份 compose。
- 量化：V100 上 GPTQ int4 技术上 min capability 60 可加载，但没有官方 Qwen3-ASR 量化权重，音频塔仍需 FP16，要自建校准集 + WER；AWQ/Marlin/INT8 W8A8 需要 SM75+，FP8 需要 SM89+。当前 FP16 是生产路径。
- `live_mode` 支持 `preload`（默认）、`lazy`、`off`；`off` 可省 live 卡约 6 GiB，`lazy` 首连要等 live 加载，尚未做真实 ExApp 压测。
- 子进程父死联动已加（worker 监视 ppid 并 kill 进程组）；未做 SIGKILL 故障注入演练。
- `Health` 必须返回精确 `OK`（LocalAI 的 gRPC readiness 要求），不能带 live 状态后缀。

## 当前状态

最终镜像 11.4 GB 已安装到 LocalAI：`/backends/qwen-asr-vllm`；模型卡 `/models/qwen3-asr-vllm.yaml`（完整）与 `/models/qwen3-asr-vllm-fast.yaml`（meeting）；两个模型都已加载/验证。

已验证：

- HTTP batch：30s、600s（29.1s/2633 字/209 段）、90min（203.4s/23813 字/1875 段）、2 并发（14.8s）、M4A；
- SSE `stream=true`：delta + done（含 segments）；
- WebSocket `/vosk`：config success、partial、8s `text`、eof final；稳态 0.4–0.7s；
- 生命周期：`Free` 后 GPU0/GPU2 归零、无孤儿；重新 LoadModel 正常；
- `batch_vllm_*` / `live_vllm_*` 透传已生效（vLLM 日志确认 `max_num_batched_tokens=4096/2048`）；
- 旧 `QWEN_ASR_CHUNK_SEC` / `_SEARCH_SEC` / `_MIN_SEC` 环境变量恢复；
- `live_mode` / `live_gpu` / WS context 已实现；`live_mode=off` 可只跑 batch。

尚未做：

- `live_mode=lazy/off` 的真实 ExApp 压测；
- 真实 90 分钟会议质量 A/B（当前是重复音频稳定性测试）；
- WS 不刷新 LocalAI idle watchdog，长 live 会话需要 keepalive/超时配置。
