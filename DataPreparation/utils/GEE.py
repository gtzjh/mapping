"""GEE client initialization utilities."""

from __future__ import annotations

import os
from pathlib import Path

import ee
import yaml


_DEFAULT_GEE_PROJECT = "mygee-459107"
_DEFAULT_GEE_PROXY = "http://localhost:7890"
_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yml"


def _load_gee_settings() -> tuple[str, str]:
    """Load GEE project/proxy settings from config.yml with env override."""
    config: dict = {}
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH, "r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}

    gee_config = config.get("gee", {})
    project = os.getenv("EE_PROJECT", gee_config.get("project", _DEFAULT_GEE_PROJECT))
    proxy = os.getenv("EE_PROXY", gee_config.get("proxy", _DEFAULT_GEE_PROXY))
    return str(project), str(proxy)


def initialize_gee_client() -> None:
    """Initialize the Earth Engine client and auth flow."""
    gee_project, gee_proxy = _load_gee_settings()

    os.environ["http_proxy"] = gee_proxy
    os.environ["https_proxy"] = gee_proxy
    os.environ["HTTP_PROXY"] = gee_proxy
    os.environ["HTTPS_PROXY"] = gee_proxy

    try:
        ee.Initialize(project=gee_project)
    except Exception as exc:
        message = str(exc).lower()
        if not any(keyword in message for keyword in ("auth", "credential", "token")):
            raise
        ee.Authenticate()
        ee.Initialize(project=gee_project)
