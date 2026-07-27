# 使用方法: `source ./huggingface.sh`

export HF_ENDPOINT=https://hf-mirror.com
HF_CACHE_ROOT=/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/.cache/huggingface
export HF_HOME="$HF_CACHE_ROOT"
export HF_HUB_CACHE="$HF_CACHE_ROOT/hub"
export HF_ASSETS_CACHE="$HF_CACHE_ROOT/assets"

export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=30
export HF_HUB_VERBOSITY=info

unset HF_HUB_OFFLINE
unset TRANSFORMERS_OFFLINE
unset HF_DATASETS_OFFLINE