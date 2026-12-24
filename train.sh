#!/usr/bin/env bash
# 从项目根目录运行 bash train.sh。目标物种见 model0/tree_species.sh。
# 命令行附加参数会被忽略，清洗成功后自动训练。
set -euo pipefail

source ./init.sh
source model0/tree_species.sh

run_dir="sync/predictors/$(date '+%Y%m%d_%H%M%S_%6N')"
[[ ! -e "$run_dir" ]]
mkdir -p -- "$run_dir"

# 数据清洗和空间切分。距离单位为米，最后一折留给学生验证。
# 清单已按每种至少 100 条记录筛选。排除名单留空，其他乔木全部保留为 background。
python -m datapreparation.data_clean \
    --run-dir "$run_dir" \
    --random-state 42 \
    --year 2017 2018 2019 2020 2021 2022 2023 2024 \
    --lifeform tree \
    --target-taxon "${TREE_SPECIES[@]}" \
    --exclude-taxon \
    --keep-ratio 1.0 \
    --bounding-box '{"lon_min":-10.0,"lon_max":40.0,"lat_min":35.0,"lat_max":70.0}' \
    --max-coordinate-uncertainty-in-meters 10 \
    --minimum-class-records 0 \
    --strict-lifeform-filter true \
    --spatial-grid-size 10000 \
    --spatial-crs 3035 \
    --spatial-buffer-distance 500 \
    --test-size 0.2 \
    --train-fold-count 9

# 模型训练。-1 自动探测可用资源，内存单位 GiB，时限单位秒，null 表示不限时。
python -m model0.train \
    --run-dir "$run_dir" \
    --random-state 42 \
    --num-cpus -1 \
    --num-gpus -1 \
    --memory-limit -1 \
    --time-limit null \
    --eval-metric f1_macro
