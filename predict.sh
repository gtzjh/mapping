#!/usr/bin/env bash
# 从项目根目录运行 bash predict.sh "模型部署目录"；相对路径以项目根目录为基准。
# 必须指定完整兼容部署包目录；其他配置集中在 predictor/pipeline.py。
# 读取 supported_years.json 允许年份中的 65 波段 int8 TIFF。
# CPU 预读 -> GPU float64 反量化和 L2 -> pinned 特征回传 pandas
# -> 原生 predict_proba -> 通用概率编码 -> CPU 写出。
# 概率波段数量及顺序来自 class_labels，末波段为原始概率 argmax 类别码。
# int16 概率缩放 10000，NoData=-32768；关闭后原子发布并保存整图恢复记录。
# 输出位于 OUTPUT_ROOT/TASK_ID/package_id/inference_id/年份/UTM/原文件名。
# 生产流程不再做年度抽样或参考重推。GPU 模型运行由部署包原生接口管理。
set -euo pipefail
export MAPPING_PREDICT_MODEL_PATH="${1:?用法: bash predict.sh 模型部署目录}"
source ./init.sh

# GDAL 块缓存上限，单位 MB。
GDAL_CACHEMAX_MB=1024
export GDAL_CACHEMAX=$((10#$GDAL_CACHEMAX_MB * 1024 * 1024))
export PREDICTOR_PROCESS_STARTED_MONOTONIC="$(python -c 'import time; print(time.monotonic())')"
exec python -m predictor.pipeline
