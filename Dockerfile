FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELSCOPE_CACHE=/cache/modelscope \
    HF_HOME=/cache/huggingface

RUN sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt \
    && pip install --no-cache-dir --no-deps -i https://mirrors.aliyun.com/pypi/simple/ qwen-asr==0.0.6
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ nagisa==0.2.11 soynlp==0.0.493

COPY app/ /app/app/
COPY cli_benchmark.py /app/cli_benchmark.py
COPY scripts/ /app/scripts/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
