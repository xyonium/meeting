#!/bin/bash
backend_dir=$(dirname $0)
export PATH="${backend_dir}/bin:${PATH}"
# huggingface_hub >= 0.30 defaults to $HF_HOME/hub; LocalAI keeps its legacy
# cache directly under /models (models--org--repo).  Point it back or every
# forced-aligner load tries the network and hangs.  LocalAI's HF_HOME can
# arrive with literal single quotes (HF_HOME="'/models'"), so strip them.
hf_cache="${HF_HUB_CACHE:-${HF_HOME:-/models}}"
hf_cache=$(printf '%s' "$hf_cache" | tr -d "\"'")
export HF_HOME="$hf_cache"
export HF_HUB_CACHE="$hf_cache"
# LocalAI runs backends as an unprivileged user whose HOME (/data/home) is
# read-only.  flashinfer's JIT logger, triton and vLLM all write under HOME;
# without this, vLLM dies with PermissionError before EngineCore starts.
export HOME=/tmp
export XDG_CACHE_HOME=/tmp/.cache
export FLASHINFER_CACHE_DIR=/tmp/flashinfer
export TRITON_CACHE_DIR=/tmp/triton
export VLLM_CACHE_ROOT=/tmp/vllm
mkdir -p "$XDG_CACHE_HOME" "$FLASHINFER_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" 2>/dev/null || true
if [ -d $backend_dir/common ]; then
    source $backend_dir/common/libbackend.sh
else
    source $backend_dir/../common/libbackend.sh
fi

startBackend $@
