# 本模块用于初始化 Google Earth Engine 客户端。
# 核心流程：设置 HTTP/HTTPS 代理，尝试按项目初始化 GEE，遇到认证错误时触发 Authenticate 后重试。
# 参考文档：Google Earth Engine Python API 的 Authenticate 与 Initialize。
# 输入：模块级默认 GEE project、代理地址，以及认证错误关键字。
# 输出：完成 ee.Initialize；函数不返回业务数据。
# 可配置参数：DEFAULT_GEE_PROJECT、DEFAULT_GEE_PROXY、AUTH_RETRY_KEYWORDS、initialize_gee_client 参数。
# 注意：代理通过环境变量暴露给 ee 客户端；非认证类异常会原样抛出。

import logging
import os

import ee


DEFAULT_GEE_PROJECT = "mygee-459107"
DEFAULT_GEE_PROXY = "http://localhost:7890"
AUTH_RETRY_KEYWORDS = ("auth", "credential", "token")


def _set_proxy_env(proxy: str) -> None:
    """Expose the proxy through both lowercase and uppercase env names."""
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ[key] = proxy


def initialize_gee_client(
    auth_retry_keywords: tuple[str, ...] = AUTH_RETRY_KEYWORDS,
) -> None:
    """Initialize the Earth Engine client and auth flow."""
    _set_proxy_env(DEFAULT_GEE_PROXY)

    try:
        ee.Initialize(project=DEFAULT_GEE_PROJECT)
        logging.info("GEE initialized successfully")
    except Exception as exc:
        message = str(exc).lower()
        if not any(keyword in message for keyword in auth_retry_keywords):
            raise
        ee.Authenticate()
        ee.Initialize(project=DEFAULT_GEE_PROJECT)
