#!/usr/bin/env bash
# 执行 source ./init.sh，加载云端 PPU 环境，配置项目资源和模型缓存。
# 模型库复用已有缓存，缺失时允许下载；缓存命中时仍可能联网检查版本。

# 云端使用预装的 mapping-ppu，本地沿用调用方的环境。
activate_mapping_ppu() {
    local conda_root="/root/miniconda3"
    local prefix="$conda_root/envs/mapping-ppu"
    if [[ -d "$prefix" && ${CONDA_PREFIX:-} != "$prefix" ]]; then
        local -  # 只在 Conda 激活期间允许其脚本读取未设置的变量。
        set +u
        source "$conda_root/etc/profile.d/conda.sh"
        conda activate "$prefix"
    fi
}
activate_mapping_ppu

# 项目缓存根目录：空值表示各模块采用自身默认位置；可指定绝对路径。
export MAPPING_CACHE_ROOT="${MAPPING_CACHE_ROOT:-}"
# 项目 CPU 并行度：-1 使用全部可用逻辑 CPU；保留外部已设置的值。
export MAPPING_NUM_CPUS="${MAPPING_NUM_CPUS:--1}"

# Hugging Face 缓存默认采用 HF_HOME 或用户缓存目录，可用 HF_CACHE_ROOT 覆盖。
HF_CACHE_ROOT="${HF_CACHE_ROOT:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}}"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$HF_CACHE_ROOT" HF_HUB_CACHE="$HF_CACHE_ROOT/hub"
export HF_ASSETS_CACHE="$HF_CACHE_ROOT/assets"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30 HF_HUB_VERBOSITY=info
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE

# TabPFN 模型缓存在同一根目录下。
export TABPFN_MODEL_CACHE_DIR="$HF_CACHE_ROOT/tabpfn" TABPFN_NO_BROWSER=1
