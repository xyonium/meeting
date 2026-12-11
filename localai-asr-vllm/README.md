# qwen-asr-vllm：Qwen3-ASR 的 LocalAI 统一后端

一个后端镜像、一个模型卡，同时提供：

- **batch**：`POST /v1/audio/transcriptions`，60 秒静音切块 + 8 路批处理 + forced aligner 时间戳；
- **live**：WebSocket `/vosk`，2 秒 chunk、每连接一个 streaming state，供 `live_transcription` ExApp 使用。

设计细节见 [DESIGN.md](DESIGN.md)。

## 为什么是两个引擎

qwen-asr 0.0.6 的 `streaming_transcribe()` 内部是同步的 `vllm.LLM.generate()`；vLLM 0.14 没有可直接使用的优先级调度。若 batch 与 live 共用一个引擎，8 路 batch 会把 2 秒的实时 chunk 堵住。

因此本后端把 batch 放在主进程、live 放在独立的 `live_worker.py` 子进程（两张卡各一个引擎）：

| 引擎 | 用途 | 关键参数（默认） |
| :--- | :--- | :--- |
| batch | gRPC `AudioTranscription` / `Stream` | 4096 ctx、4 seqs、8-way batch、`gpu_memory_utilization=0.26` |
| live | WebSocket `/vosk` | 2048 ctx、1 seq、2s chunk、`gpu_memory_utilization=0.20` |

两个引擎已实测可在同一进程、同一张 V100 上共存（`BOTH_OK`）；但生产上 batch 已占满一张卡，live 挤不进去，所以最终采用**独立 worker 进程 + 第二张卡**：batch 卡约 10.4 GiB，live 卡约 6.4 GiB。

## 实测（V100，2026-12-11）

同一段 10 分钟会议音频（10×60s，silence split），与当前生产后端 `qwen3-asr-batched` 对比：

| 路径 | 耗时 | 字符数 | 时间戳 |
|---|---|---|---|
| 当前 `qwen3-asr-batched`（transformers） | 26.5s | 2574 | 有 |
| 本后端 batch（0.26、4 seqs、8-way、forced aligner） | **29.0s** | **2633** | 有（209 段） |
| 本后端 batch，不加载 aligner | 26.2s | 2633 | 无 |
| 本后端 batch，90 分钟长音频 | **210.9s** | 23817 | 有（1874 段） |
| 本后端 batch，8 并发×60s | **19.0s** | 8×268 | 有 |

- 30s 音频：冷启动 11.1s，热态 **3.87s**（当前后端 8.0s）。
- 模型加载：batch + aligner **48.3s**；live worker 后台另约 30s。
- live：`/vosk` 2s chunk；首包冷启动 6.1s，稳态 **0.32–0.75s**；30s 音频总处理 14.0s。
- 显存：batch GPU1 26.6 GiB used（基线 16.0，引擎约 10.4）；live GPU2 25.2 GiB used（基线 19.4，约 5.8）。两卡自动选择。
- 结论：带时间戳的 batch 比当前慢约 9%，但 30s 热态快 2 倍、10 分钟文本更完整、live 同后端可用；不带时间戳时与当前持平。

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

见 [qwen3-asr-vllm.yaml](qwen3-asr-vllm.yaml)。关键 options：

```yaml
- gpu:auto
- batch_gpu_memory_utilization:0.26
- batch_max_model_len:4096
- batch_max_num_seqs:4
- batch_max_new_tokens:1024
- batch_max_inference_batch_size:8
- live_gpu_memory_utilization:0.20
- live_max_model_len:2048
- live_max_num_seqs:1
- live_max_new_tokens:128
- live_chunk_size_sec:2.0
- live_worker_port:2710
- forced_aligner:Qwen/Qwen3-ForcedAligner-0.6B
- stream_port:2703
```

`gpu:auto` 会在 `import vllm` 之前为 batch 选 free 最大且 ≥15 GiB 的卡，再为 live 选另一张 ≥7 GiB 的卡；`gpu:1` 只固定 batch 卡；live worker 有独立的 `CUDA_VISIBLE_DEVICES`。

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

- live 首包冷启动 ~6–7s（vLLM 第一次 `streaming_transcribe` 的编译/预热）；之后 0.3–0.75s。可在 `live_worker` load 后加静音 warmup，暂未做。
- batch 带对齐器比当前 transformers 后端慢约 9%（29.0s vs 26.5s，10 分钟）；不加载对齐器 26.2s。时间戳精度/209 段已对齐。
- LocalAI 的 `HF_HOME` 值可能带单引号（`'/models'`），`run.sh` 已去引号并设置 `HF_HUB_CACHE`；如果换环境，确认 HF 缓存目录与 `HF_HOME` 一致。
- 后端以 LocalAI 的非特权用户运行，`HOME` 只读；`run.sh` 把 `HOME`/flashinfer/triton/vLLM 缓存指到 `/tmp`。
- `install.sh` 需要发布 2703/tcp（compose 里加 `2703:2703`）才能让 ExApp 连 `/vosk`；当前容器只发布了 8080。
- aligner 用 `local_files_only=True`；强制对齐器缓存缺失时快速失败，不会静默下载。

## 当前状态

已实现并安装到 LocalAI：后端目录 `/backends/qwen-asr-vllm`，模型卡 `/models/qwen3-asr-vllm.yaml`，模型 `qwen3-asr-vllm` 可加载。

已验证：

- HTTP batch：30s（12 段时间戳）、600s（2633 字/209 段，26.4s）、90min（23817 字/1874 段，210.9s）；
- SSE `stream=true`：delta + done（含 segments）；
- WebSocket `/vosk`：config success、partial、8s `text`、eof final；稳态 0.3–0.75s；
- 双卡自动选择：batch 一张卡，live worker 另一张卡；旧后端 `qwen3-asr-batched` 保留可回滚。

尚未做：

- `meeting-ui` 仍指向 `LOCALAI_ASR_MODEL=qwen3-asr-batched`；切换只需把该环境变量改成 `qwen3-asr-vllm` 并重建/重启该容器（旧模型保留回滚）。
- compose 还没发布 `2703:2703`，ExApp 暂时只能在容器内访问 `/vosk`。
- live 首次请求冷启动 6–7s（之后 0.3–0.75s）；可选 warmup 未做。
