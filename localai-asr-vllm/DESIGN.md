# Qwen3-ASR vLLM 统一后端设计

> 目标：一个 LocalAI 后端镜像 `qwen-asr-vllm`，同一份 Qwen3-ASR 权重，同时服务：
>
> - **batch**：`POST /v1/audio/transcriptions`，60s 静音切块、8 路批处理、forced aligner 时间戳；
> - **live**：WebSocket `/vosk`，2s chunk、每连接一个 streaming state，供 `live_transcription` ExApp 使用。

## 1. 目标与非目标

### 目标

- 一个后端目录 / 一个模型卡 `qwen3-asr-vllm`，同时具备 batch 与 live。
- batch 指标不劣于当前 `qwen3-asr-batched`（10 分钟 26.5s、90 分钟可用、时间戳正确）。
- live 稳态 ≤1s / 2s chunk，首包在预热后 ≤3s。
- 不破坏现有 `qwen3-asr-batched`：上线前它一直是回滚路径。
- 可重复构建：Dockerfile 固定 base digest 与 vLLM/torch 版本。

### 非目标

- 不在本期做单引擎 async 调度；两引擎是明确的设计选择（见 §3）。
- 不做 diarization / 翻译；它们是独立模型或外部 LLM 的职责。
- 不改 LocalAI Go 代码；`/v1/realtime/transcription_session` 目前是 501，本期不走它。
- 不做多机分布式；单机三卡内解决。

## 2. P0（live-only）与 P1（统一）是不是干净的渐进关系

**不是。** 表面看 live-only 是 P1 的子集，但有四个跨切面约束，必须在写第一行代码前定下来：

| 关注点 | 为什么跨切面 | 能否延后 |
| :--- | :--- | :--- |
| 引擎/线程模型 | live 与 batch 都要调 `Qwen3ASRModel.LLM.generate`；qwen-asr 的 streaming 是同步阻塞调用。若 live-only 先写死单线程/单锁，P1 加 batch 必然重写。 | **不能** |
| 显存契约 | 两个引擎的 `gpu_memory_utilization`、`max_model_len`、`max_num_seqs`、`max_new_tokens` 在 `LoadModel` 时一次性确定；batch 要 4096/1024，live 只要 2048/128。 | **不能** |
| 端口/生命周期 | live 需要 `stream_port` 的 WS sidecar；LocalAI 是否发布该端口、何时启动/停止，必须在后端进程模型里定。 | **不能** |
| 公共音频层 | 文件解码（soundfile/ffmpeg）、48k s16→16k float、静音切块，batch/live 共用。 | 可以先写接口，实现随切片补 |
| forced aligner / 时间轴 | 只属于 batch，天然隔离。 | 可以延后 |
| 语言映射 | 两模式共用，抽 helper 即可。 | 可以延后 |

**结论：整体设计（P1）一次定稿；实现拆成两个纵向切片，跑在同一个骨架上。**

- 切片 A：batch engine + gRPC `AudioTranscription` / `AudioTranscriptionStream`。
- 切片 B：live engine + WS `/vosk`。
- 两个切片在接口冻结后可以并行开发，最后由 lead 集成。这样既不是“先做一个扔掉的 P0”，也不是等所有代码写完才第一次跑。

**为什么 batch 切片先做：**

1. 先验证镜像（vLLM 0.14 + torch 2.9.1 + qwen-asr 0.0.6）在 V100 上真的能 import、能跑；
2. 先确认 batch 不劣于当前后端，这是替换的唯一硬指标；
3. live 是新增能力，失败不影响现有 batch；batch 失败则整个方案没有意义。

## 3. 架构：一个后端进程，两个 vLLM 引擎

### 3.1 为什么不是单引擎

qwen-asr 0.0.6 的 `streaming_transcribe()` 内部就是同步的 `self.model.generate(...)`；`Qwen3ASRModel.LLM` 持有的是同步 `vllm.LLM`，不是 `AsyncLLMEngine`。要让 batch 和 live 共用一个引擎，必须：

- 自己用 `AsyncLLMEngine` 重写 qwen-asr 的 prompt/prefix/rollback 逻辑；
- 自己做优先级队列，保证 2s 的 live chunk 不被 8 路 batch 阻塞；
- 自己处理 KV 共享与抢占。

这是一次大重写，且 vLLM 0.14 的优先级调度能力有限。**两引擎的代价是每引擎一份 3.87 GiB 权重：4 seq 加载约 15 GiB、长音频两卡合计约 20.8 GiB；8 seq 最坏约 27.6 GiB。**

已实测：同一进程内顺序加载两个 `vllm.LLM`（各 `gpu_memory_utilization=0.18`、`max_model_len=2048`、`max_num_seqs=1`）在 V100 上成功，`BOTH_OK`。**但 vLLM 没有 per-engine 的设备选择，两个引擎共享 `CUDA_VISIBLE_DEVICES`；在生产机上 batch 已占满一张卡时，live 再也挤不进去。** 因此最终实现把 live engine 放进独立 worker 进程（`live_worker.py`），由父进程用第二个 GPU 启动它；batch 仍在父进程。这样两张卡各自有足够余量，也顺带隔离了进程崩溃/锁竞争。

### 3.2 进程/线程模型

```
LocalAI
  └─ backend.py (parent process, batch GPU)
       ├─ gRPC server (ThreadPoolExecutor, MAX_WORKERS>=4)
       │    ├─ LoadModel / Health / Free
       │    ├─ AudioTranscription        -> BatchWorker queue
       │    └─ AudioTranscriptionStream  -> BatchWorker queue (delta callback)
       ├─ BatchWorker thread (owns batch LLM)
       ├─ websockets sync server :2703 /vosk
       │    └─ per-connection state -> LiveClient (HTTP)
       └─ live_worker.py (child process, live GPU)
             └─ LiveEngine (own vLLM engine)
```

关键规则：

- **一个引擎只被一个 worker/进程调用**。BatchWorker 串行消费队列；LiveWorker 在独立进程里串行消费。绝不让两个线程同时调同一个 `LLM.generate`。
- gRPC 线程只做参数解析/文件读取/等待结果，不直接碰引擎。
- WS 的 asyncio 线程只做协议/重采样/VAD，通过 `run_in_executor` 把引擎调用丢给 LiveWorker。
- `LoadModel` 同步加载 batch engine；live engine 在后台线程加载，WS 首连接等待 `live_ready`（带超时和明确错误）。
- `Free` 先停 WS，再停两个 worker，最后释放引擎。

### 3.3 为什么 batch 不直接复用当前 `_Batcher`

当前 `_Batcher` 是“收集多个 gRPC 请求 + 每请求内部 60s 分块”的双层批处理。vLLM 的 `Qwen3ASRModel.transcribe(audio=[...])` 本身就会按 `max_inference_batch_size` 切批，且 vLLM 连续批处理会进一步合并。新后端保留：

- 每请求 60s 静音切块；
- 跨请求的动态收集（短等待窗口，例如 50ms）；
- 一次 `transcribe()` 传入合并后的 chunk 列表。

这样 10 分钟 10 块一次进引擎，达到实测 26.5s。不要退回“每 30s 一块、逐块调用”的官方 serve 路径（实测 83.4s）。

### 3.4 live_mode、vLLM 透传与分块参数

- `live_mode: preload`（默认）在模型加载后后台起 live；`lazy` 在第一个 `/vosk` 连接时起；`off` 只跑 batch，省 live 卡约 6 GiB。
- `batch_vllm_<key>` / `live_vllm_<key>` 去掉前缀后进入 `EngineConfig.extra`，原样传给 `vllm.LLM`；模型卡已用 `max_num_batched_tokens=4096/2048`，后续 `enable_sleep_mode` 等也走同一通道。
- `QWEN_ASR_CHUNK_SEC` / `_SEARCH_SEC` / `_MIN_SEC` 恢复为环境变量，同时支持同名模型卡 option。
- `live_mode=lazy/off` 尚未做真实 ExApp 压测；默认 `preload` 是延迟优先。

## 4. 接口

### 4.1 EngineConfig

```python
@dataclass
class EngineConfig:
    model_path: str
    forced_aligner: str | None
    gpu_memory_utilization: float
    max_model_len: int
    max_num_seqs: int
    max_new_tokens: int
    max_inference_batch_size: int
    enforce_eager: bool = True
    dtype: str = "float16"
```

### 4.2 BatchEngine

```python
class BatchEngine:
    has_aligner: bool

    def load(self) -> None: ...
    def enqueue(self, item: BatchItem) -> Future[BatchResult]: ...
    def transcribe(self, items: list[BatchItem]) -> list[BatchResult]: ...
    def unload(self) -> None: ...
```

`BatchItem` / `BatchResult` are defined in `engine_base.py`; `backend.py`
enqueues one item per 60 s chunk and waits on the futures in order.  The
worker, not the gRPC thread, owns the `Qwen3ASRModel.LLM` instance.

### 4.3 LiveEngine

```python
class LiveEngine:
    def load(self) -> None: ...
    def init_state(self, language: str | None, chunk_size_sec: float) -> ASRStreamingState: ...
    def feed(self, pcm16k: np.ndarray, state) -> str:   # 返回累计文本
    def finish(self, state) -> str: ...
    def unload(self) -> None: ...
```

### 4.4 公共音频层

`audio_utils.py`：

- `read_mono_16k(path)`：soundfile 优先，失败走 ffmpeg（当前生产补丁，必须带进仓库）；
- `split_at_silence(wav, sr, chunk_sec=60, search_sec=6, min_sec=20)`：20ms 帧能量最低点下刀；
- `resample_s16_to_16k(pcm_bytes, src_rate)`：Vosk 48k s16 → 16k float32；
- `join_pieces(texts)` / `smart_join`：CJK 不加空格，拉丁字母之间加空格。

## 5. 显存与 GPU 选择

### 5.1 预算（单卡 32 GB）

| 引擎 | gpu_memory_utilization | 预估 |
| :--- | ---: | ---: |
| batch（4096、4 seqs、4096 batched tokens）+ aligner | 0.26 | 加载 8.9 GiB / 长音频高水位 **14.9 GiB** |
| live（2048、1 seq） | 0.20 | **5.9 GiB** |
| **两卡最坏合计** | | **约 20.8 GiB** |

- batch 选一张 free ≥ 16 GiB 的卡（4 seq 长音频高水位 14.9 GiB）；如果切 8 seq 则要 ≥22 GiB。live 再选**另一张** free ≥ 7 GiB 的卡。4 seq 下 10 分钟实测 29.1s，live 2s chunk 稳态 0.4–0.7s。
- 如果找不到第二张卡，live 会退回 batch 卡，但大概率 OOM；日志会打印实际选择，运维据此调整。
- 当前安装 batch 在 GPU0、live 在 GPU2（auto 选空闲卡）；如果 27B/其他模型占用变化，按 §5.2 重新选。

### 5.2 GPU 选择

`LoadModel` 在 **import vllm 之前**决定 `CUDA_VISIBLE_DEVICES`：

1. 模型卡 `gpu:auto`（默认）：batch 选 free 最大且 ≥16 GiB 的卡（8 seq 需 ≥22）；live 选另一张 ≥7 GiB 的卡；
2. `gpu:1`：显式指定 batch 卡，live 仍自动选另一张；
3. 环境里已有 `CUDA_VISIBLE_DEVICES`：batch 尊重它，live worker 仍可显式覆盖到另一张卡。

注意：vLLM 在 import 时读取 `CUDA_VISIBLE_DEVICES`，所以 `qwen_asr` / `vllm` 必须**延迟 import**，不能在 `backend.py` 顶层 import。

## 6. 模型卡

```yaml
backend: qwen-asr-vllm
name: qwen3-asr-vllm
known_usecases:
  - transcript
parameters:
  model: Qwen/Qwen3-ASR-1.7B
options:
  - gpu:auto
  - batch_gpu_memory_utilization:0.26
  - batch_max_model_len:4096
  - batch_max_num_seqs:4
  - batch_max_new_tokens:1024
  - batch_max_inference_batch_size:4
  - live_gpu_memory_utilization:0.20
  - live_max_model_len:2048
  - live_max_num_seqs:1
  - live_max_new_tokens:128
  - live_chunk_size_sec:2.0
  - live_worker_port:2710
  - forced_aligner:Qwen/Qwen3-ForcedAligner-0.6B
  - stream_port:2703
artifacts:
  - name: model
    target: model
    source:
      type: huggingface
      repo: Qwen/Qwen3-ASR-1.7B
      revision: main
```

`forced_aligner` 的 0.6B 权重走 HF cache（与当前后端一致）。如果离线环境，另加 artifact。

## 7. WebSocket `/vosk` 协议

### 7.1 消息

客户端 → 服务端：

```json
{"config": {"sample_rate": 48000, "language": "zh"}}
```

随后是二进制 PCM（Vosk 约定：s16le、单声道、`sample_rate`）。

服务端 → 客户端：

```json
{"partial": "累积文本"}
{"text": "本段最终文本"}
```

控制：

- `{"eof": 1}`：结束，flush 当前 state，发 `{"text": ...}`；
- `{"reset": 1}`：丢弃当前 state，重开；
- 连接关闭：同 eof。

### 7.2 分段策略

- `chunk_size_sec=2.0`：`streaming_transcribe` 每 2s 消费一次；
- 段长上限 `max_segment_sec=8`：超过就 `finish` 并发 `{"text": ...}`，重建 state。先做固定 8s；后续可换 silero VAD；
- 每个连接一个 state；多连接在 LiveWorker 串行，2s chunk 的稳态 0.7s，3 路约 2.1s 一轮，可接受；如果不够，后续再拆多 worker。

### 7.3 端口

- 后端进程监听 `0.0.0.0:${stream_port}`；
- LocalAI 容器需要发布该端口（compose `2703:2703`），或让 ExApp 走同一 Docker 网络；
- Vosk 协议无鉴权：只开内网/防火墙白名单；不要直接暴露公网。

## 8. gRPC 方法

| 方法 | 行为 |
| :--- | :--- |
| `LoadModel` | 解析 options；选卡；加载 batch engine；后台加载 live engine；启动 WS |
| `AudioTranscription` | 读文件 → 60s 切块 → BatchWorker → 合并文本/时间戳 → `TranscriptResult` |
| `AudioTranscriptionStream` | 同上，但每完成一块 `yield delta`，最后 `final_result` |
| `AudioTranscriptionLive` | 映射到 LiveEngine；`ready` ack → delta → final；为将来 LocalAI realtime 预留 |
| `Health` | 进程存活即 OK；不要求 live engine 已加载 |
| `Free` | 停 WS、停 worker、释放引擎 |

`AudioTranscription` 的 `request.translate` / `diarize`：本期明确返回“不支持”或忽略并在 README 标注；不要假装支持。

## 9. 失败与回滚

- **上线顺序**：先装新后端、建新模型卡；旧 `qwen3-asr-batched` 不动。新卡验证通过前，生产仍走旧卡。
- **回滚**：删新模型卡 / 切回旧卡；新后端目录可保留，不影响旧后端。
- **live 失败**：batch 不受影响；WS 返回明确错误并记录。
- **batch 回归**：新卡不切生产，继续用旧卡；把差异写进报告。
- **镜像构建失败**：不影响现有后端；CI 独立 job。

## 10. 测试计划

### 10.1 无 GPU（CI / 本地）

- `audio_utils` 单测：切块边界、CJK join、48k→16k 长度、ffmpeg 回退（用 mock）。
- `config` 单测：options 解析、默认值、非法值。
- `ws_vosk` 协议单测：用 fake LiveEngine，验证 config/partial/text/eof/reset。
- `backend` 单测：用 fake BatchEngine，验证 `AudioTranscription` 的 chunk 合并与时间戳平移。
- `python -m py_compile` / `ast.parse` 全量。

### 10.2 GPU 集成（必须）

| 项 | 通过标准 |
| :--- | :--- |
| 模型加载 | 两引擎都 ready；显存 ≤14 GiB；无 OOM |
| batch 60s | 文本与当前后端一致/接近；耗时 ≤10s 热态 |
| batch 10min | 文本 ≥当前；耗时 ≤30s；时间戳单调 |
| batch 90min | 不崩；耗时可接受；无开头重复/截断 |
| SSE | `stream=true` 有 delta，最后 done |
| live 单路 | 2s chunk 稳态 ≤1s；30s 音频文本正确 |
| live 3 路 | 不串话；总延迟 ≤3s/轮 |
| 并发 | batch 运行时 live 仍能出字；live 运行时 batch 不被拖死 |
| M4A | ffmpeg 回退生效，有时间戳 |
| 回滚 | 旧卡仍可正常转写 |

### 10.3 A/B 语料

- 10 分钟合成音频（吞吐）；
- 真实 90 分钟中文会议（质量/稳定性）；
- 3 段带专名/数字的短音频（边界/时间戳）；
- M4A 手机录音（解码）。

### 10.4 实测结果（2026-12-11，V100，最终镜像）

- batch 0.26/4 seqs + aligner + `max_num_batched_tokens=4096`：600s 音频 **29.1s / 2633 字 / 209 段**；当前生产 26.5s / 2574 字。8 seq 为 15.9s。
- 90 分钟长音频：4 seq **203.4s / 23813 字 / 1875 段**；8 seq 130.6s。
- 2 并发×60s：14.8s；8 并发在 8 seq 下 9.0s。
- 30s 热态约 4.0s（当前 8.0s）；M4A 30s 11.5s。
- 模型加载：batch+aligner **58s**；live worker 后台约 30s。
- live worker（GPU2，0.20）：首包冷 6.5s，稳态 0.4–0.7s；30s 流 14.5s。
- 显存：4 seq 下 batch 卡刚加载 8.9 GiB、10 分钟后 12.0 GiB、90 分钟后 **14.9 GiB**（父 3.15 + EngineCore 11.7）；live 卡 **5.9 GiB**；两卡最坏约 **20.8 GiB**。8 seq 为 18.2/21.7 GiB。`gpu_memory_utilization` 不是硬上限；Free 后 GPU 归零。
- 生命周期：Free/重载验证无孤儿；`batch_vllm_*`/`live_vllm_*` 透传生效；错误音频返回 gRPC INTERNAL（HTTP 500），不再 200 空文本。
- 关键坑：LocalAI 的 `HF_HOME` 值可能带单引号（`'/models'`），而 hub 0.36 默认 `$HF_HOME/hub`；`run.sh` 现在会去引号并设置 `HF_HUB_CACHE`。aligner 用 `local_files_only=True`，缓存缺失时快速失败而不是网络挂起。

## 11. 实施顺序与分工

1. **Lead**：本设计 + 骨架（`config.py`、`engine_base.py`、`audio_utils.py`、`backend.py` 接口、Dockerfile）。
2. **并行切片**（接口冻结后）：
   - 切片 A（batch）：`batch_engine.py` + `AudioTranscription` / `AudioTranscriptionStream` + 单测。
   - 切片 B（live）：`live_engine.py` + `ws_vosk.py` + 单测。
3. **Lead 集成**：合并、py_compile、单测、CI 构建镜像。
4. **GPU 验证**：按 §10.2 跑；不通过就回滚，不改生产。
5. **独立审核**：另一个 agy reviewer 读 diff + 设计，重点查并发/生命周期/内存。
6. **文档/模型卡/切换**：README、install.sh、模型卡、回滚说明。

## 12. 主要风险

| 风险 | 缓解 |
| :--- | :--- |
| 两引擎显存叠加导致 OOM | batch/live 分卡；batch 0.26/4 seqs、live 0.20；压测 |
| vLLM 0.14 + torch 2.9.1 在 V100 上 arch 不含 sm_70 | 构建期断言；失败则回退 torch 2.8/cu128 或官方镜像路线 |
| 两引擎同进程初始化冲突 | 已实测 `BOTH_OK`；仍放在同一 worker 串行加载 |
| live 与 batch 抢 CPU/GIL | 两个独立 worker；引擎调用阻塞在 IPC，GIL 释放；压测 |
| WS 端口未发布 | compose 显式 `2703:2703`；README 写清 |
| Vosk 无鉴权 | 内网/防火墙；后续加 token |
| 官方 qwen-asr 0.0.6 与 vLLM 0.14 的兼容性 | 用官方镜像同款 pin；构建期 `import qwen_asr` + 短音频 smoke |
| 质量回归 | 真实 90min A/B；不通过不切生产 |
