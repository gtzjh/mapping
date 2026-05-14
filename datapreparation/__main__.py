# 用途：
#   提供 datapreparation 包级入口，统一转发到 Step6 主入口。
# 流程：
#   1. 导入 step6_fetch_GEE 模块。
#   2. 调用其 main() 启动 Step6 调度。
# 参考文档：
#   1. step6-pipeline-overhaul_81402f78.plan.md 的 C4
# 输入目录与命名：
#   1. 不直接读取；具体输入由 step6_fetch_GEE.py 中的 STEP6_USER_CONSTANTS 决定。
# 输出目录与命名：
#   1. 不直接写文件；日志和 progress 由 step6_fetch_GEE.py 管理。
# 用户可配置参数：
#   1. 无；请修改 step6_fetch_GEE.py 顶部常量映射。
# 重要说明：
#   1. 该 shim 只负责稳定包入口，不承载业务逻辑。

from __future__ import annotations

from . import step6_fetch_GEE


def main() -> None:
    """Delegate package execution to the Step6 entrypoint."""

    step6_fetch_GEE.main()


if __name__ == "__main__":
    main()
