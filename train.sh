#!/usr/bin/env bash
# 从项目根目录运行：加载初始化和分类单元配置，再启动训练。
# 可附加 --keep-ratio <比例> 设置排除名单内各分类单元的保留比例。
set -euo pipefail

source ./init.sh

TARGET_LEVEL=genus  # 分类级别：genus（属）或 species（种）；在此修改以同步分类名单。

# 加载 Bash 分类单元配置，再复制当前分类级别的数组。
source model0/taxon_target.sh
source model0/taxon_exclude.sh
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
    # 排除名单保留比例：默认 0.0，全部删除。
    --keep-ratio 0.001
    --target-taxon "${TARGET_TAXON[@]}"
    --year '[[2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]]'
    --model-groups '["tree"]'
    --bounding-box '{"lon_min":-10.0,"lon_max":40.0,"lat_min":35.0,"lat_max":70.0}'
    --max-coordinate-uncertainty-in-meters 10
    --minimum-class-records 0
    --strict-lifeform-filter true
    # 空间切分：距离单位为米，坐标系使用 EPSG 编号 本实验要求每个网格为10公里
    --spatial-grid-size 10000
    --spatial-crs 3035
    --spatial-buffer-distance 500
    # 按生态区留出的独立测试集网格比例，0.2 表示 20%。
    --test-size 0.2
    # 总空间折数：固定留出最后1折作学生验证，其余8折训练教师
    # 空间折是按照网格划分而不是样本，确保每一折之间都是空间隔离超过1km
    --train-fold-count 9
    # 训练资源：-1 自动探测可见 GPU 与容器/物理配额；内存软上限单位为 GiB，时限单位为秒，null 表示不限时。
    --num-cpus -1
    --num-gpus -1
    --memory-limit -1
    --time-limit null
    --eval-metric f1_macro
    --model-root sync/predictors
)

# 附加参数放在最后，覆盖前面的任务默认值。
exec python -m model0.train "${training_args[@]}" "$@"
