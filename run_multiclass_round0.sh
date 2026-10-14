#!/usr/bin/env bash
# 第0轮：乔木属、2020—2024年合并训练，不限定目标属，不人工排除属。
# 复用现有数据与模型设置；启动前检查冻结源码，输出写入 round0 下的时间戳目录。
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$PROJECT_ROOT"

# 本轮参数。全年份指已确认的2020—2024年，不拆分年份窗口。
RANDOM_STATE=42
TARGET_LEVEL=genus
YEAR='[[2020,2021,2022,2023,2024]]'
MODEL_GROUPS='["tree"]'
MODEL_ROOT=sync/predictors/round0

# 已确认的冻结源码版本；日志或根目录脚本的新提交不会改变这两个值。
MODEL0_TREE=f6f0745f996797624ec69de7d752ab7f5bc1b390
DATAPREPARATION_TREE=69579c87e90e5699bac71632a48807eb3e796fa6
actual_model0_tree=$(git rev-parse HEAD:model0)
actual_datapreparation_tree=$(git rev-parse HEAD:datapreparation)
source_changes=$(git status --porcelain --untracked-files=all -- model0 datapreparation)
if [[ "$actual_model0_tree" != "$MODEL0_TREE" ||
      "$actual_datapreparation_tree" != "$DATAPREPARATION_TREE" ||
      -n "$source_changes" ]]; then
    printf '%s\n' '源码检查失败：model0/ 或 datapreparation/ 与冻结基线不一致。' >&2
    exit 1
fi

printf '第0轮全属实验；年份：%s；输出根目录：%s\n' "$YEAR" "$MODEL_ROOT"

# 空名单覆盖原脚本的默认名单。其余清洗、空间划分和训练资源沿用原脚本。
# 训练结束后仍需检查输出日志中的 Run completed，不能仅根据退出码判定成功。
bash ./run_multiclass_gpu.sh \
    --random-state "$RANDOM_STATE" \
    --target-level "$TARGET_LEVEL" \
    --target-taxon \
    --exclude-taxon \
    --year "$YEAR" \
    --model-groups "$MODEL_GROUPS" \
    --model-root "$MODEL_ROOT"
