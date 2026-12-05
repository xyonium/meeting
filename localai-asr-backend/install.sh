#!/usr/bin/env bash
# 把 CI 构建的 qwen-asr 后端镜像安装到 LocalAI 的 /backends 目录。
#
# 用它代替 LocalAI 自带的「后端升级」：官方 qwen-asr 后端我们没有保留，
# 升级链路是  git PR → CI 构建镜像 → 跑这个脚本，完全由我们掌握。
#
#   ./install.sh                                  # 装 :latest
#   IMAGE=ghcr.io/xyonium/meeting-asr-backend:main ./install.sh
#
# 需要：docker、对 localai_backends 卷的写权限（root 或 docker 组）
set -euo pipefail

IMAGE=${IMAGE:-ghcr.io/xyonium/meeting-asr-backend:latest}
BACKEND=${BACKEND:-qwen-asr-batched}
VOLUME=${VOLUME:-localai_backends}
CONTAINER=${CONTAINER:-localai-api-1}
MODEL=${MODEL:-qwen3-asr-batched}

log() { printf '\033[1m==> %s\033[0m\n' "$*"; }

log "拉取 $IMAGE"
docker pull "$IMAGE"

log "卸载模型（避免占用正在替换的文件）"
docker exec "$CONTAINER" curl -s -X POST http://127.0.0.1:8080/backend/shutdown \
  -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL\"}" >/dev/null 2>&1 || true

log "解出镜像文件系统到 /backends/$BACKEND"
docker rm -f asr-backend-extract >/dev/null 2>&1 || true
docker create --name asr-backend-extract "$IMAGE" /bin/true >/dev/null
trap 'docker rm -f asr-backend-extract >/dev/null 2>&1 || true' EXIT

docker export asr-backend-extract | docker run --rm -i -v "${VOLUME}:/backends" alpine sh -c "
  set -e
  rm -rf /backends/${BACKEND}.new
  mkdir -p /backends/${BACKEND}.new
  tar -C /backends/${BACKEND}.new -xf -
  # LocalAI 用目录名 + metadata.json 里的 name 识别后端，两者必须一致
  printf '{\"name\": \"%s\", \"gallery_url\": \"\", \"installed_at\": \"%s\", \"uri\": \"oci\", \"digest\": \"%s\"}\n' \
    '${BACKEND}' \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" '${IMAGE}' > /backends/${BACKEND}.new/metadata.json
  rm -rf /backends/${BACKEND}.old
  [ -d /backends/${BACKEND} ] && mv /backends/${BACKEND} /backends/${BACKEND}.old
  mv /backends/${BACKEND}.new /backends/${BACKEND}
  rm -rf /backends/${BACKEND}.old
  chown -R 10001:10001 /backends/${BACKEND}
  du -sh /backends/${BACKEND}
"

log "重启 LocalAI 让它发现新后端"
docker restart "$CONTAINER" >/dev/null
for _ in $(seq 1 30); do
  curl -fsS -m 3 http://127.0.0.1:8080/readyz >/dev/null 2>&1 && break
  sleep 2
done

log "验证"
curl -s -X POST http://127.0.0.1:8080/backend/load \
  -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL\"}" | head -c 200
echo
log "完成。转写接口：POST /v1/audio/transcriptions  model=$MODEL"
