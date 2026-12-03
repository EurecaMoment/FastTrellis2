#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shared=/shared/242/hujianwei/benchforge-third-party
source "$shared/conda/etc/profile.d/conda.sh"
conda activate "${FASTTRELLIS2_CONDA_PREFIX:-$shared/conda/envs/fasttrellis2}"
export COREX_HOME=/usr/local/corex CUDA_HOME=/usr/local/corex
cache="$shared/cache/trellis2/host242"
export HF_HOME="$cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$cache/flex_gemm/autotune_cache.json"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$cache/flex_gemm"
if [[ -z "${FASTTRELLIS2_API_KEY:-}" ]]; then
    FASTTRELLIS2_API_KEY="$(cat "$shared/work/model-trellis/service-key")"
    export FASTTRELLIS2_API_KEY
fi
: "${FASTTRELLIS2_API_KEY:?Missing TRELLIS API key}"
exec bash "$repo/fasttrellis2/start.sh" --config "$repo/fasttrellis2/deploy/config.tianshu242-corex.json" "$@"
