"""Initialize the Earth Engine client from module-level default settings."""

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
