#!/usr/bin/env bash
# 使用 source ./init.sh：激活 Conda，配置运行库、项目资源、模型缓存和下载镜像。
# 模型库复用已有缓存，缺失时允许下载；缓存命中时仍可能联网检查版本。

# Conda 环境目录和模型缓存根目录。
CONDA_ENV=/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/.conda/envs/ag161
HF_CACHE_ROOT=/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/.cache/huggingface

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

# 项目缓存根目录：空值表示各模块采用自身默认位置；可指定绝对路径。
export MAPPING_CACHE_ROOT="${MAPPING_CACHE_ROOT:-}"
# 项目 CPU 并行度：-1 使用全部可用逻辑 CPU；保留外部已设置的值。
export MAPPING_NUM_CPUS="${MAPPING_NUM_CPUS:--1}"

# 优先加载当前环境的 C++ 运行库，满足 GDAL 所需的 CXXABI；保留已有预加载项。
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"

# 激活后设置，覆盖环境原有配置；在导入模型库前生效。
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$HF_CACHE_ROOT" HF_HUB_CACHE="$HF_CACHE_ROOT/hub"
export HF_ASSETS_CACHE="$HF_CACHE_ROOT/assets"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30 HF_HUB_VERBOSITY=info
export TABPFN_MODEL_CACHE_DIR="$HF_CACHE_ROOT/tabpfn" TABPFN_NO_BROWSER=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
