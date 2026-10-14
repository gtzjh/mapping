#!/usr/bin/env bash
# 从项目根目录运行：加载初始化和分类单元配置，再启动训练。
set -euo pipefail

source ./init.sh

TARGET_LEVEL=genus  # 分类级别：genus（属）或 species（种）；在此修改以同步分类名单。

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
