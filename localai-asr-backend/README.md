# Qwen3-ASR LocalAI 后端（分块 + 批处理）

在官方 `cuda12-qwen-asr` 后端上打的一个小补丁：把长音频切成 ~60 秒块，
一次交给 `transcribe()` 做批量推理，再把结果拼回原始时间轴。

## 为什么

| 现象 | 原因 |
| :--- | :--- |
| 10 分钟音频只有 1406 字、开头重复 | `qwen_asr` 内置分块阈值是 **1200 秒**，短于此整段灌入，模型退化 |
| 分块后逐块 HTTP 调用仍慢一倍 | gRPC 一次只处理一个文件，`max_inference_batch_size` 永远用不上 |

实测（同一模型、同一 10 分钟音频）：

| 方式 | 耗时 | 文本 |
| :--- | ---: | ---: |
| 官方后端，整段 | 90.8 s | 1406 字（开头退化） |
| 官方后端，外部切 60 s 并发调用 | 114 s | 3266 字 |
| **本补丁，内部切 60 s 批量** | **29.6 s** | **3239 字** |

批量推理本身带来 **4.0x** 加速（134.2 s → 33.6 s，8 块）。
折算 90 分钟会议约 **4.5 分钟**（自建容器约 8 分钟）。

## 构建

```bash
docker build -t ghcr.io/<org>/qwen-asr-batched:latest .
docker push ghcr.io/<org>/qwen-asr-batched:latest
```

镜像基于官方后端，只 `COPY` 一个 `backend.py`，**增量约 20 KB**，不重复打包 venv。

## 升级策略

上游 `quay.io/go-skynet/local-ai-backends` 的 qwen-asr 后端会更新。我们的做法：

1. `Dockerfile` 里按 **digest 钉死**基础镜像，不会被动漂移
2. `watch-upstream` workflow 每周检查上游 digest，变了就开 PR
3. 合并后 `build-asr-backend` 重建镜像
4. 运维跑 `./install.sh` 把新镜像装进 LocalAI

官方的 `qwen-asr` 后端目录**不在本机保留**，因此 LocalAI 的「后端升级」不会动到我们。

## 安装到 LocalAI

推荐用脚本（从镜像安装，可重复）：

```bash
./install.sh                                   # 装 :latest
IMAGE=ghcr.io/xyonium/meeting-asr-backend:main ./install.sh
```

手工方式：

LocalAI 的后端就是一个目录（`/backends/<name>/`，内含 `run.sh` + `venv`）。
两种装法：

```bash
# 1) 从 OCI 镜像解出（等价于 LocalAI 自己 install 后端时做的事）
docker cp <容器>:/backends/cuda12-qwen-asr /backends/qwen-asr-batched   # 复用已有目录
cp backend.py /backends/qwen-asr-batched/backend.py                     # 覆盖补丁文件

# 2) 或者直接把镜像层解压到 /backends/qwen-asr-batched
```

然后重启 LocalAI，用 `backend: qwen-asr-batched` 建模型配置。

## 模型配置

```yaml
backend: qwen-asr-batched
name: qwen3-asr-batched
parameters:
    model: Qwen/Qwen3-ASR-1.7B
options:
    - torch_dtype:fp16          # V100 无 BF16，必须显式指定
    - attn_implementation:sdpa
    - max_new_tokens:1024
    - max_inference_batch_size:8
```

## 可调参数（环境变量）

| 变量 | 默认 | 说明 |
| :--- | :--- | :--- |
| `QWEN_ASR_CHUNK_SEC` | `60` | 分块长度。30 s 上下文不足（实测专名错得更多），120 s 收益递减 |
| `QWEN_ASR_CHUNK_SEARCH_SEC` | `6` | 在每个块末尾多大范围内找静音点下刀 |
| `QWEN_ASR_CHUNK_MIN_SEC` | `20` | 块最短长度，避免把尾巴切成碎片 |

切点用 20 ms 帧能量最低点，不是硬切；实测 30 s→3×10 s 切分后总时长不变。

## 与官方后端的差异

只有 `AudioTranscription` 一处：

1. 用 `soundfile` 读成 16 kHz 单声道（`librosa` 负责重采样）
2. `_split_at_silence()` 切块
3. 一次性 `transcribe(audio=[(wav, sr), ...])`
4. `_join_pieces()` 拼接文本，CJK 不加空格、拉丁字母之间加空格
5. 时间戳整体平移回原时间轴（配了 `forced_aligner` 时生效）

短音频（≤ 90 s）不分块，走原路径。

## 已知限制

- 分块边界仍可能丢半句，静音点能缓解但不能消除；要彻底解决需要 VAD（如 silero）判断语音边界
- `max_inference_batch_size=8` × 60 s 块在 32 GB 卡上约占 12 GB；显存紧张时下调批大小
- 补丁不改变官方后端的其他能力（语言码映射、时间戳构建等）
