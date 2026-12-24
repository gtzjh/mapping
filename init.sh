#!/usr/bin/env bash
# 运行 train.sh 或 predict.sh 前，请在当前终端手工激活对应的 Conda 环境。
# 两个入口通过 source ./init.sh 配置 CPU 并行度和模型缓存。
# 模型库复用已有缓存，缺失时允许下载；缓存命中时仍可能联网检查版本。

# 项目 CPU 并行度：-1 使用全部可用逻辑 CPU；保留外部已设置的值。
export MAPPING_NUM_CPUS="${MAPPING_NUM_CPUS:--1}"

# 每次加载时统一使用云端共享的 Hugging Face Hub 缓存目录。
HF_CACHE_ROOT="/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/.cache/huggingface"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$HF_CACHE_ROOT" HF_HUB_CACHE="$HF_CACHE_ROOT/hub"
export HF_ASSETS_CACHE="$HF_CACHE_ROOT/assets"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30 HF_HUB_VERBOSITY=info
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE

# TabPFN 模型缓存在同一根目录下。
export TABPFN_MODEL_CACHE_DIR="$HF_CACHE_ROOT/tabpfn" TABPFN_NO_BROWSER=1
