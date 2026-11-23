<#
.SYNOPSIS
在当前激活的项目环境中串行检查 Python 文件，兼容 Windows PowerShell 5.1。

.DESCRIPTION
按仓库的 environment.yml 准备并激活本机项目环境，在该终端提交代码或运行本脚本。
安装 hook 前检查 git config --show-origin --get core.hooksPath 和现有 hook。
linked worktree 可能共享 hook；允许尚无配置文件的主工作区继续提交：
    pre-commit install --config .github/workflows/.pre-commit-config.yaml --allow-missing-config

合入 main 前，可在准备合入的干净分支上检查本分支改动的文件：
    pre-commit run --config .github/workflows/.pre-commit-config.yaml --from-ref main --to-ref HEAD

从仓库根目录运行：
    .\.github\workflows\python-check.ps1                    # 仅检查暂存区版本，支持部分暂存
    .\.github\workflows\python-check.ps1 .                  # 检查整个仓库的工作区当前内容
    .\.github\workflows\python-check.ps1 model0             # 递归检查目录中的工作区当前内容
    .\.github\workflows\python-check.ps1 path\to\file.py     # 检查单个文件的工作区当前内容
    .\.github\workflows\python-check.ps1 "中文目录\有 空格.py"

所有模式显式使用 .github/workflows/.pre-commit-config.yaml。
无参数时直接运行 pre-commit run，由 pre-commit 保存并恢复未暂存修改。
指定目录时通过 Git 枚举已跟踪文件及未被忽略的新文件；只保留实际存在的
.py 文件，排除已删除文件。显式指定文件时直接检查该文件，不受 Git 忽略
规则影响。指定路径中没有 Python 文件时成功退出，不转为暂存区检查。
指定路径时运行 pre-commit run --files，检查工作区当前内容。

检查顺序：Ruff 修复、格式化、复查、格式复查、py_compile、mypy、Pylint、
Semgrep。首次失败即停止。Ruff 修改文件也算失败并阻止提交；请检查修改、
手动重新暂存后再次运行。本脚本不自行 stash、重新暂存或提交。

退出码：0 表示通过或没有目标文件；Git 和 pre-commit 的非零退出码原样传递。
pre-commit 通常以 1 表示检查失败或文件被修改，以 3 表示意外错误。
路径解析等 PowerShell 原生错误直接报告并以非零状态退出。
脚本以带 BOM 的 UTF-8 保存，确保 PowerShell 5.1 正确读取中文。
#>
param(
    [string]$Path
)

$ErrorActionPreference = 'Stop'
$previousEncoding = [Console]::OutputEncoding

try {
    # Git 的 -z 输出使用 UTF-8；避免系统代码页将中文文件名解码损坏。
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $repositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    Push-Location -LiteralPath $repositoryRoot
    try {
        $preCommitArguments = @(
            'run', '--config', '.github/workflows/.pre-commit-config.yaml'
        )
        if (-not $PSBoundParameters.ContainsKey('Path')) {
            & pre-commit @preCommitArguments
            exit $LASTEXITCODE
        }

        $target = Get-Item -LiteralPath $Path
        if ($target.PSIsContainer) {
            $gitArguments = @(
                'ls-files', '-z', '--cached', '--others', '--exclude-standard',
                '--', ":(literal)$($target.FullName.Replace('\', '/'))"
            )
            $gitOutput = (& git @gitArguments) -join "`n"
            $gitExitCode = $LASTEXITCODE
            if ($gitExitCode -ne 0) {
                exit $gitExitCode
            }
            $files = @(
                $gitOutput.Split([char]0, [StringSplitOptions]::RemoveEmptyEntries) |
                    Where-Object { $_ -cmatch '\.py$' -and (Test-Path -LiteralPath $_ -PathType Leaf) } |
                    Sort-Object -Unique |
                    ForEach-Object { "./$_" }
            )
        }
        else {
            $files = @(
                if ($target.Name -cmatch '\.py$') {
                    (Resolve-Path -LiteralPath $target.FullName -Relative).Replace('\', '/')
                }
            )
        }

        if ($files.Count -eq 0) {
            Write-Host '指定路径中没有需要检查的 Python 文件。'
            exit 0
        }

        $preCommitArguments += @('--files') + $files
        & pre-commit @preCommitArguments
        exit $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
}
finally {
    [Console]::OutputEncoding = $previousEncoding
}
