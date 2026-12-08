# AGENT

- 本项目使用conda管理环境，环境名称为 `mapping`，后续运行和测试使用 `conda run -n mapping <command>`  或先显式激活的 `mapping` 环境。
- R 脚本使用 `renv` 管理环境并运行。


## 项目全局环境变量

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
- `sync` 目录由用户使用`FreeFileSync`手动同步。


## 云服务端更新代码

- `mapping` 项目已经在github设为公开，因为我实在不想每次都设置key
- 使用 `until git pull; do :; done` 在远端拉取
- 绝对不能直接从本地上传代码到服务端


## worktree

- 需要调用 `worktree` skill来创建新的branch，并把worktree设置在 `.worktrees/` 目录下
- 需要把项目根目录的 `sync/` 、 `LargeImages/` 和 `.tmp/` 目录都软连接到对应的worktree里面

```text
mapping/
├── sync/                         # 共享目录
├── LargeImages/                  # 共享目录
├── .tmp/                         # 共享目录
└── .worktrees/
    └── <worktree名称>/
        ├── sync/        -> ../../sync/
        ├── LargeImages/ -> ../../LargeImages/
        └── .tmp/        -> ../../.tmp/
```

*箭头表示软链接，指向项目根目录中的对应共享目录*


## `article/`目录下工作时

- 读取该目录下的 `AGENTS.md` 的要求
