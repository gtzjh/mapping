# AGENT

通用规则适用于仓库内的所有变更；专门章节仅在其声明的任务、目录或模块范围内生效。

- 本地 Python 脚本、测试及 Ruff、Pylint 检查使用 `conda run -n ag <command>`（或等效的显式环境激活方式）；服务器使用 `init.sh` 配置的 Conda 环境。
- 不做 `mypy` 检查，不运行 `py_compile`。
- R 脚本和测试从项目根目录使用 `Rscript <file>` 运行，不需要 `conda`。

## 项目全局环境变量

- `MAPPING_CACHE_ROOT`：缓存根目录；默认空，使用各模块默认位置。空间切分缓存为指定根目录下的 `.cache-spatial-split/`，未指定时为 `model0/utils/.cache-spatial-split/`。
- `MAPPING_NUM_CPUS`：CPU 并行核心数上限；默认 `-1` 使用全部可用逻辑核心，正整数指定上限。目前用于空间切分的交集并行；在导入模块前设置，`init.sh` 会保留外部设置值。

## 国家和地区代码

- 处理国家或地区代码列时，必须显式设置缺失值策略。`"NA"` 是 Namibia 合法的 ISO 3166-1 alpha-2 代码，不是缺失值。pandas 使用 `keep_default_na=False`；R 显式设置 `na.strings`，并确保合法的 `"NA"` 不被识别为缺失。
- 过滤这些列的缺失值前，确认合法的 `"NA"` 已被保留。

## 测试目录组织

- 新增或迁移测试时，`tests/` 下的目录层级必须对应被测源码的目录层级；不得将业务测试文件直接平铺在 `tests/` 根目录，也不按 Python、R 等语言另行分组。
- `model0/` 的测试放在 `tests/model0/`，其 `utils/` 子模块的测试放在 `tests/model0/utils/`；`datapreparation/` 的测试放在 `tests/datapreparation/`，其 `step4/`、`step1_3_0_wcvp/` 等子目录的测试放在对应的同名测试子目录；`predictor/` 的测试放在 `tests/predictor/`。以后新增源码子目录时沿用此映射，不为没有测试的模块创建空目录。
- 测试归属按实际被测模块确定，不仅依据测试文件名。跨模块流程测试放在所属业务的入口层目录；例如 `train.sh` 的训练启动测试归入 `tests/model0/`，`step4_clean.R` 的配置、年度流程和整体输出验收归入 `tests/datapreparation/`，直接测试 `datapreparation/step4/` 子模块的文件归入 `tests/datapreparation/step4/`。
- 静态测试样例集中放在 `tests/fixtures/<业务名>/`，例如 `tests/fixtures/allergome/`；运行生成的临时文件遵循工作区临时文件规则，不混入静态样例目录。
- 仅调整目录结构时保留已有测试文件名。移动测试后，必须同步核对源码、样例和启动脚本的定位，以及调用脚本和运行说明中的旧路径；不能批量替换所有 `parents[...]`，应区分测试文件自身与被测源码的 `__file__`。
- 从项目根目录运行测试：Python 使用 `conda run -n ag python -m pytest <测试路径>`，R 使用 `Rscript <测试文件路径>`。目录调整后须核对测试用例无丢失，并联合检查导入、mock 和日志状态的隔离，避免测试依赖收集或执行顺序；仍须遵守静态检查门禁及本地空间切分测试禁令。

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

## Ruff、Pylint 检查与修正

- 每次新建或修改 `.py` 文件后，对目标文件执行 Ruff 检查、自动修复和格式化，并执行 Pylint 检查、修正发现的问题。
- Ruff 和 Pylint 配置分别以 `pyproject.toml` 中的 `[tool.ruff]`、`[tool.pylint]` 及其子表为准。
- `ruff check`、`ruff format --check` 和 `pylint` 均通过后，才能进行动态测试；之后再次修改代码，须重新执行以下流程，直到全部通过。
- Pylint 不提供自动修复；须根据检查结果修改代码，再重新执行完整流程。
- 将示例路径替换为实际目标文件；多个文件用空格分隔。

```bash
conda run -n ag ruff check path/to/file.py --fix
conda run -n ag ruff format path/to/file.py
conda run -n ag ruff check path/to/file.py
conda run -n ag ruff format path/to/file.py --check
conda run -n ag pylint path/to/file.py
```

**"禁止使用静态检查与格式化抑制标记：** 严禁在代码中新增、保留或使用任何用于跳过、禁用、忽略 Ruff 和 Pylint 检查或格式化的注释标记，包括但不限于 `# noqa`、`# ruff: ignore`、`# ruff: disable`、`# ruff: file-ignore`、`# fmt: skip`、`# fmt: off/on`、`# isort: skip`、`# pylint: disable`、`# pylint: skip-file` 等。遇到检查错误时，必须通过修改代码解决根本问题，不得通过添加抑制标记、修改检查配置、排除检查文件或绕过质量检查流程规避问题。如果确实无法合理修复，必须向用户说明原因并请求明确授权，严禁自行降低代码质量标准。"

## Tach 架构检查

以下任一变动完成后，必须在项目根目录执行 Tach：

- 新增、修改、删除或重命名 `predictor/` 或 `model0/` 下的 Python 文件。
- 新增、修改、删除或重命名 `tests/predictor/` 或 `tests/model0/` 下的 Python 文件，或 Tach 已登记的其他 Python 模块。
- 修改 `pyproject.toml` 中的 `[tool.tach]` 及其子表，或 `predictor/`、`model0/`、`tests/predictor/`、`tests/model0/` 下的 `tach.domain.toml`。
- 在其他 Python 文件中新增、修改或删除对 `predictor` 或 `model0` 的导入，或新增、删除、重命名包含此类导入的文件；包括 `TYPE_CHECKING` 内的导入和动态导入。

```bash
conda run -n ag tach check
```

涉及新建或修改 Python 文件时，先按“Ruff、Pylint 检查与修正”完成静态检查，再运行 Tach；仅删除文件或修改 Tach 配置时，直接运行 Tach。发生上述变动时，在相应动态测试、提交代码或发起 PR 前，Tach 必须以退出码 0 通过。检查通过后再次发生上述变动，须重新执行。

Tach 全局配置位于 `pyproject.toml` 的 `[tool.tach]`；`predictor` 和 `model0` 的内部模块与公开接口分别由各自目录下的 `tach.domain.toml` 维护，测试消费者依赖由 `tests/predictor/tach.domain.toml` 和 `tests/model0/tach.domain.toml` 维护。`pyproject.toml` 同时保留 Ruff 和 Pylint 配置。统一从项目根目录运行检查。由于当前 `root_module = "ignore"`，新增的 `predictor` 或 `model0` 消费模块须登记到 Tach 模块配置并声明允许的依赖；不得通过排除文件、忽略违规或无依据地放宽依赖来绕过检查。

`model0` 内部统一使用 `model0.*` 包导入，从项目根目录通过 `bash train.sh` 启动，脚本使用 `python -m model0.train`。训练入口只依赖数据清洗、数据加载、教师训练、蒸馏和评估模块；数据加载只依赖空间切分工具，其余阶段互不依赖。空间切分工具对生产模块仅公开既有 `SpatialSplitter` 类；两个既有私有辅助函数仅向对应白盒测试开放，不得用于生产模块。不得添加重叠的 `model0` 源码根目录来兼容短导入，避免 domain 配置被重复加载。

Tach 不能完整检查模块属性、动态导入和回调。审查时仍须确认生产模块之间只调用已登记的公开函数或既有公开类，不访问私有函数或模块变量、常量；Tach 通过不代表这些访问均已自动检查。
