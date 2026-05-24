# 用途：
#   提供 `python -m datapreparation.gee` 的包执行入口。
# 流程：
#   1. 调用 main.py 中的 main()。
#   2. main() 只输出使用提示，不解析命令行参数。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
# 输入目录与命名：
#   1. 不读取输入；项目脚本负责读取文件并向 GEEcrawler 传入 input_df。
# 输出目录与命名：
#   1. 不写输出；仅在终端打印提示。
# 用户可配置参数：
#   1. 无；请通过 GEEcrawler 构造器或 step6_fetch_GEE.py 配置。
# 重要说明：
#   1. 本入口不提供 CLI 参数，避免隐藏配置入口。

from __future__ import annotations

from .main import main


if __name__ == "__main__":
    main()
