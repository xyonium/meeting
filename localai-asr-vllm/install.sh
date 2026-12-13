#!/usr/bin/env bash
# 把 CI 构建的 qwen-asr-vllm 后端镜像安装到 LocalAI 的 /backends 目录。
#
#   ./install.sh
#   IMAGE=ghcr.io/xyonium/meeting-asr-vllm-backend:main ./install.sh
set -euo pipefail

IMAGE=${IMAGE:-ghcr.io/xyonium/meeting-asr-vllm-backend:latest}
BACKEND=${BACKEND:-qwen-asr-vllm}
VOLUME=${VOLUME:-localai_backends}
CONTAINER=${CONTAINER:-localai-api-1}
MODEL=${MODEL:-qwen3-asr-vllm}
MODEL_YAML=${MODEL_YAML:-$(cd "$(dirname "$0")" && pwd)/qwen3-asr-vllm.yaml}
MODEL_YAML_FAST=${MODEL_YAML_FAST:-$(cd "$(dirname "$0")" && pwd)/qwen3-asr-vllm-fast.yaml}
PORT=${PORT:-2703}

log() { printf '\033[1m==> %s\033[0m\n' "$*"; }

log "拉取 $IMAGE"
if [ "${SKIP_PULL:-0}" = "1" ]; then
  echo "SKIP_PULL=1, using local image $IMAGE"
else
  docker pull "$IMAGE"
fi

log "卸载模型（避免占用正在替换的文件）"
docker exec "$CONTAINER" curl -s -X POST http://127.0.0.1:8080/backend/shutdown \
  -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL\"}" >/dev/null 2>&1 || true

log "解出镜像文件系统到 /backends/$BACKEND"
docker rm -f asr-vllm-extract >/dev/null 2>&1 || true
docker create --name asr-vllm-extract "$IMAGE" /bin/true >/dev/null
trap 'docker rm -f asr-vllm-extract >/dev/null 2>&1 || true' EXIT

docker export asr-vllm-extract | docker run --rm -i -v "${VOLUME}:/backends" alpine sh -c "
  set -e
  rm -rf /backends/${BACKEND}.new
  mkdir -p /backends/${BACKEND}.new
  tar -C /backends/${BACKEND}.new -xf -
  printf '{\"name\": \"%s\", \"gallery_url\": \"\", \"installed_at\": \"%s\", \"uri\": \"oci\", \"digest\": \"%s\"}\n' \
    '${BACKEND}' \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" '${IMAGE}' > /backends/${BACKEND}.new/metadata.json
  rm -rf /backends/${BACKEND}.old
  [ -d /backends/${BACKEND} ] && mv /backends/${BACKEND} /backends/${BACKEND}.old
  mv /backends/${BACKEND}.new /backends/${BACKEND}
  rm -rf /backends/${BACKEND}.old
  chown -R 10001:10001 /backends/${BACKEND}
  du -sh /backends/${BACKEND}
"

# The image may predate the HF cache/quote fix; the installed run.sh is the
# authoritative copy and is safe to refresh without rebuilding the image.
SRC_DIR=$(cd "$(dirname "$0")" && pwd)
if [ -f "$SRC_DIR/run.sh" ]; then
  docker cp "$SRC_DIR/run.sh" "$CONTAINER:/backends/$BACKEND/run.sh"
  docker exec "$CONTAINER" chmod 0755 "/backends/$BACKEND/run.sh" || true
fi

if [ -f "$MODEL_YAML" ]; then
  log "复制模型卡到 /models"
  docker cp "$MODEL_YAML" "$CONTAINER:/models/qwen3-asr-vllm.yaml"
  # docker cp preserves the caller's 0600 mode; LocalAI runs as uid 10001 and
  # will fail with "permission denied" when it tries to read the model card.
  docker exec "$CONTAINER" chown 10001:10001 /models/qwen3-asr-vllm.yaml
  docker exec "$CONTAINER" chmod 0644 /models/qwen3-asr-vllm.yaml
fi

if [ -f "$MODEL_YAML_FAST" ]; then
  log "复制 fast 模型卡到 /models"
  docker cp "$MODEL_YAML_FAST" "$CONTAINER:/models/qwen3-asr-vllm-fast.yaml"
  docker exec "$CONTAINER" chown 10001:10001 /models/qwen3-asr-vllm-fast.yaml
  docker exec "$CONTAINER" chmod 0644 /models/qwen3-asr-vllm-fast.yaml
fi

log "重启 LocalAI 让它发现新后端"
docker restart "$CONTAINER" >/dev/null
for _ in $(seq 1 30); do
  curl -fsS -m 3 http://127.0.0.1:8080/readyz >/dev/null 2>&1 && break
  sleep 2
done

log "验证（模型首次加载会拉 vLLM 引擎，约 30-60s）"
curl -s -X POST http://127.0.0.1:8080/backend/load \
  -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL\"}" | head -c 400
echo
log "完成。batch: POST /v1/audio/transcriptions model=$MODEL"
log "live:  ws://<gpu-host>:$PORT/vosk （记得在 compose 发布 $PORT）"
