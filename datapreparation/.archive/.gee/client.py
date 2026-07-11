# 用途：
#   初始化 Step6 使用的 Google Earth Engine 客户端，并按需设置代理。
# 流程：
#   1. 根据 RunConfig.gee_proxy 设置或清理 HTTP/HTTPS 代理环境变量。
#   2. 首次使用 RunConfig.gee_project 调用 ee.Initialize。
#   3. 初始化完成或确认同一 project 已初始化后记录 gee_client_ready。
#   4. 重复初始化同一 project 时跳过；若切换 project 则直接报错，避免状态混用。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
#   2. Google Earth Engine Python API ee.Initialize
# 输入目录与命名：
#   1. 不读取本地数据文件；只接收 RunConfig。
# 输出目录与命名：
#   1. 不写本地文件；只初始化 Earth Engine 客户端状态。
# 用户可配置参数：
#   1. gee_project
#   2. gee_proxy
# 重要说明：
#   1. 不做命令行参数解析；代理和项目都来自 step6_fetch_GEE.py 顶部常量。

from __future__ import annotations

import logging
import os
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import ee

LOGGER = logging.getLogger(__name__)
_initialized_project: str | None = None


class _RunConfigLike(Protocol):
    gee_project: str
    gee_proxy: str | None


def _redact_proxy(proxy_url: str | None) -> str:
    if not proxy_url:
        return ""

    parsed = urlsplit(proxy_url)
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port is not None else ""
    if parsed.username or parsed.password:
        netloc = f"***:***@{host}{port}"
    else:
        netloc = f"{host}{port}"
    return urlunsplit((parsed.scheme, netloc, "", "", ""))


def configure_proxy(proxy_url: str | None) -> None:
    """按需设置或清理 Earth Engine 访问使用的 HTTP/HTTPS 代理。"""

    proxy = proxy_url.strip() if isinstance(proxy_url, str) else ""
    for env_name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if proxy:
            os.environ[env_name] = proxy
        else:
            os.environ.pop(env_name, None)
    if proxy:
        LOGGER.debug("phase=ee_proxy_configured proxy=%s", _redact_proxy(proxy))
    else:
        LOGGER.debug("phase=ee_proxy_cleared")


def initialize_ee(config: _RunConfigLike) -> None:
    """初始化 Earth Engine Python 客户端。"""
    global _initialized_project

    LOGGER.debug(
        "phase=ee_initialize_start project=%s proxy=%s",
        config.gee_project,
        _redact_proxy(config.gee_proxy),
    )

    # 已初始化到同一 project 时，直接报告客户端可用。
    if _initialized_project is not None:
        if _initialized_project == config.gee_project:
            LOGGER.debug("phase=ee_initialize_skip project=%s", config.gee_project)
            LOGGER.info("phase=gee_client_ready")
            return
        raise RuntimeError(
            "Earth Engine already initialized with a different project: "
            f"{_initialized_project} != {config.gee_project}"
        )

    # 首次运行时按配置准备代理并初始化 Earth Engine。
    configure_proxy(config.gee_proxy)
    ee.Initialize(project=config.gee_project)
    _initialized_project = config.gee_project
    LOGGER.debug("phase=ee_initialize_complete project=%s", config.gee_project)
    LOGGER.info("phase=gee_client_ready")


__all__ = ["configure_proxy", "initialize_ee"]
