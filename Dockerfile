FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# 国内构建走镜像源；CI（海外 runner）用 build-arg 覆盖成官方源
ARG APT_MIRROR=mirrors.aliyun.com
ARG PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELSCOPE_CACHE=/cache/modelscope \
    HF_HOME=/cache/huggingface

RUN sed -i "s|http://archive.ubuntu.com/ubuntu|http://${APT_MIRROR}/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://${APT_MIRROR}/ubuntu|g" /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -i ${PIP_INDEX} -r requirements.txt \
    && pip install --no-cache-dir --no-deps -i ${PIP_INDEX} qwen-asr==0.0.6
RUN pip install --no-cache-dir -i ${PIP_INDEX} nagisa==0.2.11 soynlp==0.0.493

COPY app/ /app/app/
COPY cli_benchmark.py /app/cli_benchmark.py
COPY scripts/ /app/scripts/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
