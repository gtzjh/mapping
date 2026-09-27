#!/usr/bin/env bash
# 用途：从当前 HEAD 创建独立分支和 worktree，并链接原仓库的数据目录。
# 用法：./worktree.sh test1
# 输出：.worktree/test1，分支 worktree/test1。
# 注意：不复制未提交修改；整个 LargeImages 和 sync 共享，包括预测输出和日志。
# 创建后请进入 worktree，手动修改 model0/predict.py 中的 UTM_ZONES。
set -euo pipefail

# 可调整配置：相对于脚本所在仓库根目录的父目录、分支前缀和共享目录。
WORKTREE_PARENT=".worktree"
BRANCH_PREFIX="worktree/"
LINK_DIRS=("LargeImages" "sync")

die() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}

# 校验单个名称参数；仅接受以字母或数字开头的字母、数字、下划线和连字符。
parse_arguments() {
    if [[ $# -ne 1 ]]; then
        die "用法：$0 NAME"
    fi

    if [[ ! $1 =~ ^[[:alnum:]][[:alnum:]_-]*$ ]]; then
        die "NAME 必须以字母或数字开头，并且只能包含字母、数字、下划线和连字符：$1"
    fi

    NAME=$1
}

# 从脚本位置定位仓库根目录，设置 REPO_ROOT、TARGET、BRANCH 和 BASE_COMMIT。
resolve_paths() {
    local script_dir

    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) \
        || die "无法定位脚本目录"

    if ! REPO_ROOT=$(git -C "$script_dir" rev-parse --show-toplevel 2>/dev/null); then
        die "脚本所在位置不在 Git 仓库中：$script_dir"
    fi
    REPO_ROOT=$(cd -- "$REPO_ROOT" && pwd -P) \
        || die "无法解析仓库根目录"

    if ! BASE_COMMIT=$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null); then
        die "无法解析当前 HEAD；仓库可能尚未有提交"
    fi

    TARGET="$REPO_ROOT/$WORKTREE_PARENT/$NAME"
    BRANCH="${BRANCH_PREFIX}${NAME}"
}

# 所有可预见冲突在创建前检查；检查源目录、目标、分支及 HEAD 中的链接路径冲突。
# 未提交修改仅警告；不复制、不提交、不清理用户文件。
preflight() {
    local link_dir source tracked_paths worktree_parent status_output

    for link_dir in "${LINK_DIRS[@]}"; do
        source="$REPO_ROOT/$link_dir"
        if [[ ! -d "$source" ]]; then
            die "共享源目录不存在或不是目录：$source"
        fi

        if ! tracked_paths=$(git -C "$REPO_ROOT" ls-tree -r --name-only "$BASE_COMMIT" -- "$link_dir"); then
            die "无法检查当前 HEAD 中的链接路径：$link_dir"
        fi
        if [[ -n "$tracked_paths" ]]; then
            die "当前 HEAD 已包含链接路径，无法安全创建软链接：$link_dir"
        fi
    done

    if [[ -e "$TARGET" || -L "$TARGET" ]]; then
        die "目标路径已存在（包括悬空软链接）：$TARGET"
    fi

    worktree_parent="$REPO_ROOT/$WORKTREE_PARENT"
    if [[ -e "$worktree_parent" || -L "$worktree_parent" ]] \
        && [[ ! -d "$worktree_parent" ]]; then
        die "worktree 父路径不是目录：$worktree_parent"
    fi

    if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$BRANCH"; then
        die "分支已存在：$BRANCH"
    fi

    status_output=$(git -C "$REPO_ROOT" status --porcelain --untracked-files=all)
    if [[ -n "$status_output" ]]; then
        printf '警告：当前仓库有未提交修改；新 worktree 仅从当前 HEAD 创建，不会复制这些修改。\n' >&2
    fi
}

# 创建分支/worktree，逐一建立绝对软链接；失败保留现场并明确报告，不自动删除。
create_worktree() {
    local link_dir source destination

    if ! git -C "$REPO_ROOT" worktree add -b "$BRANCH" "$TARGET" "$BASE_COMMIT"; then
        die "创建 worktree 失败；已保留现场，未自动清理：$TARGET"
    fi

    for link_dir in "${LINK_DIRS[@]}"; do
        source="$REPO_ROOT/$link_dir"
        destination="$TARGET/$link_dir"
        if ! ln -s -- "$source" "$destination"; then
            die "创建软链接失败：$destination；已保留现场，未自动清理：$TARGET"
        fi
    done
}

# 打印路径、分支和进入目录后手动调整 UTM_ZONES 的提示。
report_success() {
    printf '已创建 worktree：%s\n' "$TARGET"
    printf '分支：%s\n' "$BRANCH"
    printf '进入目录：cd %q\n' "$TARGET"
    printf '请手动修改 model0/predict.py 中的 UTM_ZONES。\n'
}

main() {
    parse_arguments "$@"
    resolve_paths
    preflight
    create_worktree
    report_success
}

main "$@"
