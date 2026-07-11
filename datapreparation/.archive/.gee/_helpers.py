# 用途：
#   存放 Step6 GEE 工具模块共享的小型本地辅助函数，避免在多个文件里重复定义。
# 流程：
#   1. 调用方按兼容字段名顺序读取对象属性。
#   2. 缺少属性时抛出清晰错误，便于配置模型与测试替身共用。
# 参考文档：
#   1. Python getattr / hasattr
# 输入目录与命名：
#   1. 不读取本地文件；只接收内存对象与候选属性名。
# 输出目录与命名：
#   1. 无本地输出；返回匹配到的属性值。
# 用户可配置参数：
#   1. 无。
# 重要说明：
#   1. 本模块只放无副作用的小辅助函数，供 input.py / partition.py 等复用。

from __future__ import annotations

from typing import Any


def get_attr(obj: object, *names: str) -> Any:
    """Return the first existing attribute from a list of compatible names."""

    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    joined_names = ", ".join(names)
    raise AttributeError(f"对象缺少必需属性: {joined_names}")


__all__ = ["get_attr"]
