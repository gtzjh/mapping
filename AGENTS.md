# AGENT

- 本项目使用conda管理环境，环境名称为 `ag`，后续运行和测试使用 `conda run -n ag <command>`  或先显式激活的 `ag` 环境。
- R 脚本和测试从项目根目录使用 `Rscript <file>` 运行，不需要 `conda`。
- 执行 `article/` 目录下的写作任务前，读取并遵循 `article/AGENTS.md`。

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

每次新增或修改 Python 或 R 文件后，负责修改的 Agent 应立即从仓库根目录主动检查本次改动的所有 Python 和 R 文件，无需等待暂存或提交。运行前，确保当前环境可调用 pre-commit 及对应钩子所需的工具，并已按项目配置准备好相关依赖。

```sh
pre-commit run --files path/to/file.py path/to/file.R
```

检查失败或工具自动改写文件后，核对并修正改动，从头重跑检查，全部通过后再运行动态测试。禁止跳过或抑制检查。提交时，已安装的钩子会自动复查暂存内容。

## 防御性表达识别与修改

审阅或修改英文正文、补充材料、图注和表注时适用。

需要修改的特征：

1. 否定上下文没有提及的对象或观点，或与之划清界限。例：`X was outside the criteria.`、`X is not intended to represent Y.`、`X are not intrinsic types of Y.`
2. 先提出上下文没有设定的目标，再说做不到或没做。例：`This study does not examine X.`、`Comparison with X requires further data.`
3. 用途或范围声明，提前限定读者如何理解结果。例：`X is intended to inform Y.`、`X serves as guidance.`
4. 预先否认可控性或可操作性。例：`X is beyond the direct control of managers.`、`X is not a directly adjustable input.`
5. 用“X 做不到”代替“Y 能做到”，如 `X alone does not identify Z.` 应改为 `Y identifies Z.`；或在正面句后附加论证尾句说明某事物不够用，如 `..., illustrating why X alone may not reveal Z.`
6. 同一个否定句式在全文反复出现。
7. 局限声明出现在局限章节以外，或与局限章节内容重复。
8. 用否定形式重复已正面说过的规则。例：前文已写 `using only measured records`，后文又写 `Imputed values were never reused as measured records.`

需要人工判断：同一概念上叠加限定语（如 `model-relative`、`relative potential`、`model-defined`），只列出位置提示用户判断，不自动修改。

识别线索：

- 没有上下文铺垫、却能在审稿意见中找到对应问题的否定或划界句，多半是为回应审稿人加入的，应优先检查。
- 检索词（只用于定位候选句，出现不等于防御性表达）：`rather than`、`instead`、`whereas`、`but not`、`by themselves`、`alone`、`not intended to`、`does not examine`、`beyond the control`、`was outside`、`never`。

修改原则：

- 最小化修改：优先删去整句或半句；只有删除会破坏语法或指代时，才改写为正面陈述。
- 删句后检查相邻句的指代（如 `these`、`this`）是否仍然成立。
- 修改英文时同步修改对应的中文注释；改写遵守 PNAS 写作规则（不引入新的连字符）。
