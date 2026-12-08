# meeting

本地会议转写与纪要系统：音频/视频 → 说话人分离 + 声纹 → 逐字稿 → 会议纪要 → Nextcloud 归档 / Talk 推送。

全套跑在自有 GPU 上（3× Tesla V100-SXM3-32GB / SM 7.0 / 无 BF16），不依赖外部 API。

## 组成

| 目录 | 说明 |
| :--- | :--- |
| `app/` | 服务本体：ASR 引擎、说话人分离、声纹、词表、纪要生成、Web UI |
| `scripts/` | 命令行工具、诊断脚本、服务启动 |
| `localai-asr-backend/` | 给 LocalAI 用的 Qwen3-ASR 后端（分块 + 批处理） |

## 架构

```
音频 ──► ffmpeg 16k 单声道
          │
          ├─► 说话人分离 + 声纹匹配（FunASR CAM++ / VAD，本容器内 GPU）
          │
          └─► 按说话人分段 ──► ASR
                               │
                               ├─ local  ：本容器内加载 Qwen3-ASR-1.7B（FP16）
                               └─ localai：调用 LocalAI 的 qwen3-asr-batched 后端
          │
          └─► 词表纠错 ──► 纪要生成 ──► Nextcloud / Talk
```

`localai` 模式把 ASR 模型交给 LocalAI 统一调度：本容器不再占那 5 GB 显存，
模型加载/换出由 LocalAI 管。两种模式输出一致，切换只需改环境变量。

## 环境变量

| 变量 | 默认 | 说明 |
| :--- | :--- | :--- |
| `ASR_BACKEND` | `local` | `local` 本地推理；`localai` 走 LocalAI |
| `LOCALAI_BASE_URL` | `http://127.0.0.1:8080` | LocalAI 地址；容器部署时用 `http://172.17.0.1:8080`（宿主机网关） |
| `LOCALAI_ASR_MODEL` | `qwen3-asr-batched` | 模型名 |
| `LOCALAI_ASR_CONCURRENCY` | `8` | 并发请求数；后端会把这些请求合成一批，8 路是实测拐点 |
| `ASR_DEVICE` | `cuda:0` | 分离/声纹所在设备 |
| `QWEN_ASR_MODEL_PATH` | `/models/qwen3-asr-1.7b` | 本地模式的权重路径 |
| `VOICEPRINT_STORE_PATH` | `/data/voiceprints.json` | 声纹库 |
| `MINUTES_LLM_BASE_URL` | 由 `LOCALAI_BASE_URL` 推导（自动补 `/v1`） | 纪要 LLM 地址；容器里**不能**用 `127.0.0.1` |
| `MINUTES_LLM_MAP_MODEL` | `qwen3.5-4b-artemis` | 分段整理；关思考后实测 ~5 s/块 |
| `MINUTES_LLM_REDUCE_MODEL` | `qwen3.8-27b-…-mtp` | 写概览/润色 |
| `MINUTES_LLM_DISABLE_THINKING` | `0` | `1` 时发 `chat_template_kwargs.enable_thinking=false`；实测 4B 一块 5 分钟 → 5 秒 |
| `MINUTES_LLM_TIMEOUT` | `600` | 单次 LLM 超时；27B 冷启动建议 `1200` |
| `NEXTCLOUD_BASE_URL` | — | Nextcloud 地址；配置后启用纪要归档 |
| `NEXTCLOUD_USER` / `NEXTCLOUD_APP_PASSWORD` | — | 归档服务账号（当前 `meeting-bot`） |
| `NEXTCLOUD_DEPARTMENTS_FILE` | `/data/departments.json` | 部门 → 组 / 目录 / Talk 房间映射 |
| `NEXTCLOUD_TALK_ROOM` | — | 默认 Talk 房间 token |
| `MEETING_API_TOKEN` | — | 设置后 `/v1/*` 需要 `Authorization: Bearer` |

## 语言参数

`language` 接受 ISO 码（`zh`、`en`、`zh-CN`）或完整英文名（`Chinese`）。
引擎内部统一归一化后再交给 qwen_asr —— 它只认完整名，直接传 `zh` 会抛
`ValueError: Unsupported language: Zh`。

## LocalAI 后端

`localai-asr-backend/` 是官方 `cuda12-qwen-asr` 后端的补丁版：

- 长音频按静音点切 60 s 块，一次批量推理
- 动态批处理：把并发进来的多个请求合成一批（8 路并发实测 24.8× 实时）
- 镜像基于官方 digest，增量约 8 KB

详见 [localai-asr-backend/README.md](localai-asr-backend/README.md)。

## Nextcloud 归档

纪要生成后可一键归档到 Nextcloud，按部门做只读共享并推送 Talk。配置、目录结构和
认证说明见 [NEXTCLOUD.md](NEXTCLOUD.md)。

## 构建

```bash
# 服务镜像
docker build -t meeting-asr-service:v2.0 .

# LocalAI 后端镜像（CI 也会自动构建）
docker build -t meeting-asr-backend localai-asr-backend
```

## 实测

10 分钟会议音频，同一台机器：

| 环节 | 耗时 |
| :--- | ---: |
| 说话人分离 + 声纹 | ~32 s |
| ASR（LocalAI，60 段 8 并发） | 24.2 s（24.8× 实时） |
| **端到端** | **56.7 s** |

容器显存：本地模式 5,612 MiB → LocalAI 模式约 1.1 GB（只剩声纹/分离模型）。

生产容器由 Arcane 的项目 `meeting` 管理（`docker-compose.yml` 即其 compose），
端口映射 `8920:8920`，`network_mode` 为 bridge。
