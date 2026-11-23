#!/usr/bin/env bash
# 在当前激活的项目环境中运行 pre-commit。路径相对于仓库根目录。
# 无参数检查暂存区；传文件或目录检查工作区当前内容。
# 示例：bash .github/workflows/python-check.sh model0
set -e

CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")/../.."
check=(pre-commit run --config .github/workflows/.pre-commit-config.yaml)
if (( $# == 0 )); then
    exec "${check[@]}"
fi

target=$1
files=()
if [[ -d "$target" ]]; then
    # 保存 NUL 分隔的输出，以便先处理 Git 的退出状态，再逐个读取文件名。
    listing=$(mktemp "${TMPDIR:-/tmp}/python-check.XXXXXXXXXX")
    trap 'rm -f -- "$listing"' EXIT
    git --literal-pathspecs ls-files -z --cached --others --exclude-standard \
        --deduplicate -- "$target" > "$listing"
    while IFS= read -r -d '' file; do
        if [[ "$file" == *.py && -f "$file" ]]; then
            files+=("./$file")
        fi
    done < "$listing"
elif [[ ! -e "$target" ]]; then
    printf '找不到指定路径 %s\n' "$target" >&2
    exit 1
elif [[ -f "$target" && "$target" == *.py ]]; then
    case "$target" in
        /*) files=("$target") ;;
        *)  files=("./${target#./}") ;;
    esac
fi

if (( ${#files[@]} == 0 )); then
    echo '指定路径中没有需要检查的 Python 文件。'
    exit 0
fi
"${check[@]}" --files "${files[@]}"
