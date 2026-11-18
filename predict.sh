#!/usr/bin/env bash
# 接口：bash predict.sh [--model-dir "模型部署目录"] [--year '[[2024]]'] [--output-dir "任务目录"]。
# 默认模型为 20261118_202735_685292 训练得到的 NN_TORCH 学生部署包。
# 默认年份组与 train.sh 相同（2017—2024）；输出目录省略时使用自动时间戳。
# 指定目录直接作为任务目录，不追加任务或模型标识；目录必须尚不存在。
# 模型目录必须为完整兼容部署包；其他配置集中在 predictor/predict.py。
# 读取 supported_years.json 允许年份中的 65 波段 int8 TIFF。
# CPU 预读 -> GPU float64 反量化和 L2 -> pinned 特征回传 pandas
# -> 原生 predict_proba -> 通用概率编码 -> CPU 写出。
# 概率波段数量及顺序来自 class_labels，末波段为原始概率 argmax 类别码。
# int16 概率缩放 10000，NoData=-32768；关闭后原子发布并保存整图恢复记录。
# 输出位于任务目录/年份/UTM/原文件名，log 和 .state 同处任务目录。
# 生产流程不再做年度抽样或参考重推。GPU 模型运行由部署包原生接口管理。
set -euo pipefail
source ./init.sh

# 默认使用本轮蒸馏的 NN_TORCH 完整部署包，路径相对于项目根目录。
MODEL_DIR="sync/predictors/20261118_202735_685292/deploy/student_nn_torch"

# GDAL 块缓存上限，单位 MB。
GDAL_CACHEMAX_MB=1024
export GDAL_CACHEMAX=$((10#$GDAL_CACHEMAX_MB * 1024 * 1024))
# 用户追加的参数放在最后，覆盖脚本中的默认模型和年份。
prediction_args=(
    --model-dir "$MODEL_DIR"
    --year '[[2017,2018,2019,2020,2021,2022,2023,2024]]'
)
exec python -m predictor.predict "${prediction_args[@]}" "$@"
