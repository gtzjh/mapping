#!/usr/bin/env bash
# 从项目根目录运行 bash predict.sh。默认预测所有可用年份，输出目录按时间戳命名。
# 可用 --year '[[2024]]' 指定年份，--output-dir 指定尚不存在的输出目录。
set -euo pipefail

source ./init.sh

# GDAL 块缓存上限为 1 GiB，单位为字节。
export GDAL_CACHEMAX=$((1024 * 1024 * 1024))

# 模型路径相对于项目根目录，-1 表示使用全部可见 GPU 设备。
# 用户追加的参数放在最后，覆盖脚本中的默认值。
exec python -m predictor.predict \
    --model-dir "sync/predictors/20261118_202735_685292/deploy/student_nn_torch" \
    --n-devices -1 \
    --n-jobs 1 \
    "$@"
