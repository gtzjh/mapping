#!/usr/bin/env bash
# 多分类 GPU 入口：激活环境，设置缓存，加载 Bash 分类单元配置，再将任务参数传入 Python。
set -euo pipefail

# Conda 环境目录。
CONDA_ENV=/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/.conda/envs/ag161-cuda124

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# 已准备的模型缓存；TabPFN 权重位于 tabpfn 子目录。
HF_CACHE_ROOT=/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/.cache/huggingface
HF_MIRROR_ENDPOINT=https://hf-mirror.com

# 激活后导出，覆盖环境原有配置；模型权重只从本地读取。
export HF_HOME="$HF_CACHE_ROOT" HF_HUB_CACHE="$HF_CACHE_ROOT/hub"
export HF_ENDPOINT="$HF_MIRROR_ENDPOINT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TABPFN_NO_BROWSER=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export TABPFN_MODEL_CACHE_DIR="$HF_CACHE_ROOT/tabpfn"

# 最后一个分类级别参数决定使用哪组分类单元数组；其余附加参数保持原样。
TARGET_LEVEL=genus
target_level_next=false
for argument in "$@"; do
    if "$target_level_next"; then
        TARGET_LEVEL=$argument
        target_level_next=false
    else
        case "$argument" in
            --target-level) target_level_next=true ;;
            --target-level=*) TARGET_LEVEL=${argument#*=} ;;
        esac
    fi
done

# 加载 Bash 分类单元配置，再复制当前分类级别的数组。
source model0/target_taxon.sh
source model0/exclude_taxon.sh
EXCLUDE_TAXON=()
TARGET_TAXON=()
case "$TARGET_LEVEL" in
    genus)
        TARGET_TAXON=("${TARGET_GENUS[@]}")
        EXCLUDE_TAXON=("${EXCLUDE_GENUS[@]}")
        ;;
    species)
        TARGET_TAXON=("${TARGET_SPECIES[@]}")
        EXCLUDE_TAXON=("${EXCLUDE_SPECIES[@]}")
        ;;
esac

# 任务参数；附加命令行参数可覆盖这些值。
training_args=(
    # 复杂值使用 JSON，true/false/null 使用小写；年份任务为整数列表，生活型组无组名。
    --random-state 42
    --target-level "$TARGET_LEVEL"
    --exclude-taxon "${EXCLUDE_TAXON[@]}"
    --target-taxon "${TARGET_TAXON[@]}"
    --year '[[2022,2023,2024],[2020,2021,2022,2023,2024],[2017,2018,2019,2020,2021,2022,2023,2024]]'
    --model-groups '["tree"]'
    --bounding-box '{"lon_min":-10.0,"lon_max":40.0,"lat_min":35.0,"lat_max":70.0}'
    --max-coordinate-uncertainty-in-meters 10
    --minimum-class-records 3
    --strict-lifeform-filter true
    # 空间切分：距离单位为米，坐标系使用 EPSG 编号。
    --spatial-grid-size 10000
    --spatial-crs 3035
    --spatial-buffer-distance 100
    --train-fold-count 8
    # 训练资源：内存单位为 GB，时限单位为秒；null 表示不限时。
    --num-cpus 15
    --num-gpus 1
    --memory-limit 250
    --time-limit null
    --eval-metric f1_macro
    --model-root sync/predictors
)

# 附加参数放在最后，覆盖前面的任务默认值。
exec python model0/main_multiclass.py "${training_args[@]}" "$@"
