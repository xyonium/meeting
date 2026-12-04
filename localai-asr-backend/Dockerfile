# 官方 qwen-asr 后端（cuda12, v5.1.1），按 digest 固定
# 只 COPY 一个 backend.py，增量约 20 KB；venv / run.sh / lib 全部复用基础镜像层
FROM quay.io/go-skynet/local-ai-backends@sha256:87ddb38678a704cb2014b37247e3c75226e12175a6f45b45a548f11cf0cb3534

LABEL org.opencontainers.image.title="qwen-asr-batched"
LABEL org.opencontainers.image.description="Qwen3-ASR LocalAI backend with silence-aware chunking and batched inference"
LABEL org.opencontainers.image.source="https://github.com/xyonium/meeting"

# 官方镜像的 / 就是后端目录本体（backend.py、run.sh、venv、common/ 都在根下）
COPY backend.py /backend.py
