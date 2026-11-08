#!/usr/bin/env bash
# 从项目根目录运行。示例：bash predict.sh --output-root LargeImages/predictions/predictor/run-01
# 使用已有模型在单张 GPU 上逐年处理 HDD 影像。云端非登录 Shell 先执行
# source /opt/conda/etc/profile.d/conda.sh；启动前确认 GPU 可用，此脚本不获取 GPU 锁。
#
# 输入：<input-root>/<年份>/<UTM>/*.tif。只处理模型 supported_years.json 支持的年份。
# 没有 --years 参数；若只跑某几年，让 --input-root 指向只含这些年份目录的输入根目录。
# 默认树木任务要求 65 个 int8 波段（A00–A63、LULC），NoData 为 -128。仅处理 LULC=2、
# 64 维特征均非 NoData 且不全为零的像元；特征反量化并做 L2 归一化，再用原折的变换和校准。
# 输入影像和源模型只读。模型只加载一次；影像顺序处理，同一影像内按窗口预读、GPU 计算和写出。
#
# 输出：<output-root>/<模型标识>/<年份>/<UTM>/<原文件名>.tif，保留源影像的空间信息。
# 前四个波段依次对应 Alnus、Betula、Fagus、background，概率 = int16 存储值 × 0.0001；
# 第五波段为类别码 1、2、3、0，按未量化概率判类，并列取靠前者。各波段 NoData 为 -32768。
# 影像写完关闭后才原子替换正式文件；整图无有效像元记为 empty，不生成 TIFF。
#
# 状态目录 .state/ 位于 <output-root>/<模型标识>/ 下。恢复时保持输入路径、输出根目录和模型选择不变。
# .state/<年份>/completion.json 中的输入和模型身份都匹配时，written 须有正式文件，
# empty 须为零个有效像元且无正式文件；不符合条件的影像重新处理。
# 各次独立任务应使用不同输出根目录；输出与工作区 .tmp/ 须在同一文件系统，以便原子更新状态。
# 年度审核默认开启：每个 UTM 固定抽 5 张（不足则全选），复用样本清单；核对整图，并对首个
# 有效窗口做参考重推。审核检查输出一致性，不计算地面真值 F1。结合 .state/run_summary.json
# 和进程退出码判断任务是否完成。
set -euo pipefail

source ./init.sh

# 默认配置选择 TabM_r124_c03_BAG_L1 的 S1F7（child_index=6），网络用 FP16，内部批量 32768。
# PREDICTOR_SELECTION 可指向其他配置；显式设为空字符串时使用原完整模型。
export PREDICTOR_SELECTION="${PREDICTOR_SELECTION-predictor/c03_f7_fp16.json}"

# GDAL 影像块缓存上限（MB），用于减少重复读取影像块的磁盘 I/O。
GDAL_CACHEMAX_MB=1024
export GDAL_CACHEMAX=$((10#$GDAL_CACHEMAX_MB * 1024 * 1024))

# --model-dir 是 sync/predictors/<模型标识>/autogluon/ 中的模型标识，不是本次运行编号。
prediction_args=(
    --model-dir 20261016_210437_322492
    --input-root LargeImages/masked
    --output-root LargeImages/predictions
    # 留空选择全部 UTM（含 33N）；例如追加 --utm-zones 32N 33N 可限定分区。
    --utm-zones
    --target-level genus
    --model-group tree
    # 窗口边长单位为像元，预测批量为每次模型调用的最大像元数。
    --read-window-size 1024
    --prediction-batch-size 262144
    # 原完整模型驻留时可用的内存比例上限。
    --persist-max-memory 0.4
)

# 附加参数放在最后，覆盖前面的默认值。
export PREDICTOR_PROCESS_STARTED_MONOTONIC="$(python -c 'import time; print(time.monotonic())')"
exec python -m predictor.pipeline "${prediction_args[@]}" "$@"
