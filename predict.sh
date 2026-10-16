#!/usr/bin/env bash
# 从项目根目录运行：加载初始化，设置 GDAL 缓存，再启动单 GPU 多分类影像推理。
set -euo pipefail

source ./init.sh

# GDAL 影像块缓存上限（MB），用于减少重复读取影像块的磁盘 I/O。
GDAL_CACHEMAX_MB=1024
export GDAL_CACHEMAX=$((10#$GDAL_CACHEMAX_MB * 1024 * 1024))

# 默认推理参数；MODEL_DIR 只填写训练时间戳，并人工核对模型组。
prediction_args=(
    --model-dir 20261014_182102_003018
    --input-root LargeImages/masked
    --output-root LargeImages/predictions
    # 独立字符串参数；附加 --utm-zones 且不填写分区可选择全部分区。
    --utm-zones 29N 30N 31N 32N 34N 35N 36N 37N
    --target-level genus
    --model-group tree
    # 窗口边长单位为像元，预测批量为每次模型调用的最大像元数。
    --read-window-size 1024
    --prediction-batch-size 4096
    # 模型驻留占可用内存的比例上限，范围为 (0,1]。
    --persist-max-memory 0.4
)

# 附加参数放在最后，覆盖前面的默认值。
exec python model0/multiclass_predict.py "${prediction_args[@]}" "$@"
