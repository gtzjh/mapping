# CLAUDE

* Use `ASD-STE100` to communicate with me and write the implementation plan before action.

通用规则适用于仓库内的所有变更；专门章节仅在其声明的任务、目录或模块范围内生效。

- 本项目使用 `conda run -n ag` 运行 `pytest` 和 `ruff` 检查，不做 `mypy` 检查，不运行 `py_compile`
- Python 脚本、测试、linters 和类型检查器均使用 `conda run -n ag <command>`（或等效的显式环境激活方式）。
- R 脚本和测试从项目根目录使用 `Rscript <file>` 运行，不需要 `conda`。

## 国家和地区代码

- 处理国家或地区代码列时，必须显式设置缺失值策略。`"NA"` 是 Namibia 合法的 ISO 3166-1 alpha-2 代码，不是缺失值。pandas 使用 `keep_default_na=False`；R 显式设置 `na.strings`，并确保合法的 `"NA"` 不被识别为缺失。
- 过滤这些列的缺失值前，确认合法的 `"NA"` 已被保留。

## `datapreparation/` 规则

以下规则仅适用于可直接运行的预处理入口脚本，不适用于 `__init__.py`、`utils/`、内部辅助模块和 `.archive/`。

1. 入口脚本必须能够独立运行，不得依赖其他脚本中的文件局部变量。
2. 用户可调整的模块级配置必须使用大写命名，集中放在模块说明和导入语句之后、主要逻辑之前，并用简短注释说明用途、默认值、格式或单位。
3. 每个入口脚本顶部必须有简洁的中文说明，记录用途、核心流程、输入、输出、可配置参数和重要注意事项；参考文档按需记录。修改脚本行为、输入、输出或配置后，同时更新说明。


## 云服务器运行前检查

- 云服务器配置为 120C 400G，环境为debian，已安装 AutoGluon，DuckDB 的 `spatial` 模块已准备好。
- 从项目根目录运行 `python model0/main_binary.py` 或 `python model0/main_multiclass.py`，不需要额外处理包导入。
- `run_multiclass_gpu.sh` 训练结束后直接退出，不自动启动 CPU 保活；需要时手动运行 `bash ./keepcpualive.sh 50`。
- `sync` 目录由用户手动同步
- 不要在本地运行空间切分测试。
