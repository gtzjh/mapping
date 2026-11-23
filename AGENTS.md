# AGENT

- 本地 Python 脚本、测试及静态检查均使用 `conda run -n ag <command>` 或显式激活的 `ag` 环境。
- 服务器使用 `init.sh` 配置的 Conda 环境。
- R 脚本和测试从项目根目录使用 `Rscript <file>` 运行，不需要 `conda`。

## 项目全局环境变量

- `MAPPING_CACHE_ROOT`：缓存根目录；默认空，使用各模块默认位置。空间切分缓存为指定根目录下的 `.cache-spatial-split/`，未指定时为 `model0/utils/.cache-spatial-split/`。
- `MAPPING_NUM_CPUS`：CPU 并行核心数上限；默认 `-1` 使用全部可用逻辑核心，正整数指定上限。目前用于空间切分的交集并行；在导入模块前设置，`init.sh` 会保留外部设置值。

## 国家和地区代码

- 处理国家或地区代码列时，必须显式设置缺失值策略。`"NA"` 是 Namibia 合法的 ISO 3166-1 alpha-2 代码，不是缺失值。pandas 使用 `keep_default_na=False`；R 显式设置 `na.strings`，并确保合法的 `"NA"` 不被识别为缺失。
- 过滤这些列的缺失值前，确认合法的 `"NA"` 已被保留。

## 测试目录组织

`tests/` 下的目录结构须与被测业务模块的目录结构一致。

## `datapreparation/` 规则

以下规则仅适用于可直接运行的预处理入口脚本，不适用于 `__init__.py`、`utils/`、内部辅助模块和 `.archive/`。

1. 入口脚本必须能够独立运行，不得依赖其他脚本中的文件局部变量。
2. 用户可调整的模块级配置必须使用大写命名，集中放在模块说明和导入语句之后、主要逻辑之前，并用简短注释说明用途、默认值、格式或单位。
3. 每个入口脚本顶部必须有简洁的中文说明，记录用途、核心流程、输入、输出、可配置参数和重要注意事项；参考文档按需记录。修改脚本行为、输入、输出或配置后，同时更新说明。


## 云服务器运行前检查

- 云服务器使用 NVIDIA A100-SXM4-80GB GPU，显存为 80 GB；CPU 核数、主机内存和操作系统以服务器实际配置为准。
- 远程训练在具名 `tmux` 会话的窗口内以前台方式启动。启动前检查已有会话和训练进程，避免重复启动；启动后提供 `tmux attach -t <会话名>` 连接命令。
- 从项目根目录运行 `bash train.sh`；脚本负责加载环境、分类单元配置和训练参数。
- `train.sh` 训练结束后直接退出，不自动启动保活任务。
- `sync` 目录由用户手动同步。
- 不要在本地运行空间切分测试；本地选择 pytest 测试范围时须排除相关测试。

## 静态检查

- 每次新建或修改 `.py` 文件后，从项目根目录对目标文件串行执行：Ruff 自动修复和格式化 → Ruff 复查 → `py_compile` → mypy → Pylint。任一步失败即停止，修正代码后从 Ruff 重新开始。全部通过后再运行动态测试。以下命令中的示例路径须替换为实际路径，多个文件用空格分隔。

- Ruff、`py_compile`、mypy 和 Pylint 均须覆盖本次新增或修改的所有 `.py` 文件。不得跳过检查步骤、排除目标文件、忽略失败退出码或通过修改配置规避错误。
- 禁止新增、保留或使用抑制 Ruff、mypy、Pylint 检查或跳过格式化的注释，包括 `# noqa`、`# ruff: ignore`、`# ruff: disable`、`# ruff: file-ignore`、`# fmt: skip`、`# fmt: off/on`、`# isort: skip`、`# type: ignore`（含指定错误码的形式）、`# mypy: ignore-errors`、`# pylint: disable`、`# pylint: skip-file` 等。遇到错误须修正代码。确实无法合理修复时，须向用户说明原因并请求明确授权。

### Ruff 检查

按项目根目录的 `ruff.toml` 执行自动修复和格式化，再检查结果。

```bash
ruff check path/to/file.py --fix
ruff format path/to/file.py
ruff check path/to/file.py
ruff format path/to/file.py --check
```

### py_compile 编译检查

使用当前 Conda 环境的 Python 编译目标文件。

```bash
python -m py_compile path/to/file.py
```

### mypy 类型检查

使用项目根目录的 `mypy.ini` 对同一组文件执行严格类型检查。

```bash
python -m mypy --config-file mypy.ini path/to/file.py
```

### Pylint 检查

按项目根目录的 `.pylintrc` 执行检查，并手动修正发现的问题。

```bash
pylint path/to/file.py
```
