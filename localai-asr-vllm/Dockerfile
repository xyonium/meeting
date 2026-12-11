# Dedicated LocalAI backend: qwen-asr-vllm
#
# LocalAI backend images are NOT standalone rootfs: they are unpacked into
# /backends/<name> inside the LocalAI runtime container, which supplies
# /lib64, /usr/lib, CUDA driver libs, etc.  The image itself contains only
# python/ + venv/ + common/ + the backend files.
#
# Therefore the build has two stages:
#   builder (python:3.12-slim) - has a normal libc/loader, so the portable
#                                venv can run and install vLLM 0.14.0;
#   scratch                    - carries only the relocatable backend payload.
#
# Do NOT `FROM qwenllm/qwen3-asr`: that is a complete Ubuntu rootfs, not a
# LocalAI backend directory.  Do NOT try to run the final scratch image
# directly; LocalAI runs /run.sh inside its own runtime container.
ARG BASE_BACKEND_IMAGE=quay.io/go-skynet/local-ai-backends@sha256:87ddb38678a704cb2014b37247e3c75226e12175a6f45b45a548f11cf0cb3534

# Source of the official qwen-asr backend payload (relocatable venv, qwen-asr
# 0.0.6, grpcio, backend_pb2, common/).  Only COPY --from is used, so this
# stage never needs to be runnable.
FROM ${BASE_BACKEND_IMAGE} AS upstream

FROM python:3.12-slim AS builder

# Runtime deps for torch/vLLM/soundfile.  The final scratch image relies on the
# LocalAI runtime for the loader; the builder needs these to execute the
# portable Python and to import the wheels during verification.
RUN apt-get update && apt-get install -y --no-install-recommends       libgomp1 libnuma1 libsndfile1 ca-certificates     && rm -rf /var/lib/apt/lists/*

# Install uv from PyPI; pulling a second registry image (ghcr) makes an
# otherwise cached build fail whenever ghcr is unreachable.
RUN pip install --no-cache-dir uv==0.6.14
COPY --from=upstream / /backend/
COPY relocate_venv.py /tmp/relocate_venv.py
COPY requirements-vllm.txt /tmp/requirements-vllm.txt

# Point the portable venv at /backend/python so the builder's normal libc can
# execute it.  finalize() at the end restores the relocatable layout.
RUN python3 /tmp/relocate_venv.py --prepare /backend

# torch 2.9.1+cu128 still carries sm_70 (V100); vLLM 0.14.0 pins exactly this
# torch.  --index-strategy unsafe-best-match lets uv mix PyPI (vLLM) with the
# PyTorch cu128 index (torch/torchvision/torchaudio).
RUN uv pip install --python /backend/venv/bin/python --no-cache \
      --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      --index-strategy unsafe-best-match \
      --reinstall-package torch \
      --reinstall-package torchvision \
      --reinstall-package torchaudio \
      -r /tmp/requirements-vllm.txt

# The base ships flash-attn compiled against torch 2.5.1.  After the torch
# 2.9.1 upgrade its .so has undefined symbols (_ZN3c105Error...), and vLLM's
# rotary-embedding path imports flash_attn even on V100 where FA2 is
# unsupported.  V100 cannot use FA2 anyway, so drop it and let vLLM fall back
# to the Triton/torch path.
RUN rm -rf /backend/venv/lib/python3.12/site-packages/flash_attn \
           /backend/venv/lib/python3.12/site-packages/flash_attn_2_cuda* \
           /backend/venv/lib/python3.12/site-packages/flash_attn-*.dist-info

# The base's /lib is its old CUDA runtime.  torch 2.9/vLLM carry their own
# nvidia-* CUDA 12.8 libs; keeping the old /lib ahead on LD_LIBRARY_PATH is a
# classic cu121/cu128 symbol mismatch.  The import check below runs after this
# removal, so a missing library fails the build, not production.
RUN rm -rf /backend/lib

# vLLM/torch dlopen libnuma and libgomp at runtime.  The scratch image cannot
# rely on the LocalAI runtime having them, so bundle the two shared libraries
# in the backend's lib/ (libbackend.sh prepends it to LD_LIBRARY_PATH).
RUN mkdir -p /backend/lib && \
    cp -a /usr/lib/x86_64-linux-gnu/libnuma.so.1* \
          /usr/lib/x86_64-linux-gnu/libgomp.so.1* \
          /backend/lib/ && \
    ls -l /backend/lib

# ffmpeg for M4A/AAC and video audio extraction.  Put it under /backend/bin;
# run.sh prepends that directory to PATH at runtime.
RUN mkdir -p /backend/bin && \
    if command -v ffmpeg >/dev/null 2>&1; then \
      cp "$(command -v ffmpeg)" /backend/bin/ffmpeg; \
    else \
      /backend/venv/bin/python -c "import tarfile,urllib.request; urllib.request.urlretrieve('https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz','/tmp/ff.tar.xz'); tarfile.open('/tmp/ff.tar.xz','r:xz').extractall('/tmp')" && \
      cp /tmp/ffmpeg-*-amd64-static/ffmpeg /backend/bin/ffmpeg && \
      rm -rf /tmp/ffmpeg-*-amd64-static /tmp/ff.tar.xz; \
    fi && chmod 0755 /backend/bin/ffmpeg

# Backend code (replaces the base's transformers backend.py).
COPY backend.py audio_utils.py config.py engine_base.py batch_engine.py live_engine.py live_client.py live_worker.py ws_vosk.py /backend/
COPY run.sh /backend/run.sh
COPY verify_backend.py /tmp/verify_backend.py
RUN chmod +x /backend/run.sh && \
    /backend/venv/bin/python -m py_compile \
      /backend/backend.py /backend/audio_utils.py /backend/config.py \
      /backend/engine_base.py /backend/batch_engine.py /backend/live_engine.py \
      /backend/live_client.py /backend/live_worker.py /backend/ws_vosk.py

# Build-time verification.  No GPU required: torch's arch flags tell us
# whether V100 (sm_70) is in the wheel; imports prove the vLLM/qwen-asr
# combination resolves.
RUN BACKEND_DIR=/backend /backend/venv/bin/python /tmp/verify_backend.py

# Restore venv/bin/python3 -> ../../python/bin/python3 and home = ../python,
# plus #!/usr/bin/env python3 shebangs, so LocalAI can unpack the image at any
# /backends/<name> path.
RUN python3 /tmp/relocate_venv.py --finalize /backend && \
    grep -q '^home = ../python$' /backend/venv/pyvenv.cfg && \
    readlink /backend/venv/bin/python3 | grep -qx '../../python/bin/python3'

# Two layers (runtime + venv) mirror the official backend layout; LocalAI
# launches /run.sh, which sources common/libbackend.sh and execs
# venv/bin/python backend.py.
FROM scratch AS final
COPY --from=builder /backend/python /python
COPY --from=builder /backend/common /common
COPY --from=builder /backend/venv /venv
COPY --from=builder /backend/lib /lib
COPY --from=builder /backend/bin /bin
COPY --from=builder \
  /backend/backend.py \
  /backend/backend.proto \
  /backend/backend_pb2.py \
  /backend/backend_pb2_grpc.py \
  /backend/audio_utils.py \
  /backend/config.py \
  /backend/engine_base.py \
  /backend/batch_engine.py \
  /backend/live_engine.py \
  /backend/live_client.py \
  /backend/live_worker.py \
  /backend/ws_vosk.py \
  /backend/run.sh \
  /backend/Makefile \
  /backend/install.sh \
  /
