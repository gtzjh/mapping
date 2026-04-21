"""Load Xiaoxiang proxy settings from module-level default values."""

import requests


DEFAULT_PROXY_URLS = {
    "dynamic": (
        "http://1362372820558303232:uE8kb07X@"
        "http-dynamic-S02.xiaoxiangdaili.com:10030"
    ),
    "short": (
        "http://1362083351628238848:tXGaoQSX@"
        "http-short.xiaoxiangdaili.com:10010"
    ),
}


def _test_proxy(proxies):
    """
    测试代理是否可用（通过访问GBIF API）
    
    Args:
        proxies: 代理字典
    """
    try:
        test_url = "https://api.gbif.org"
        response = requests.get(test_url, proxies=proxies, timeout=10)
        if response.status_code == 200:
            # print(response.text)
            print(f"[Proxy] Proxy test successful (returned 200)")
            return None
        else:
            print(f"[Proxy] Proxy test failed")
            return None
    except Exception as e:
        print(f"[Proxy] Proxy test failed: {e}")
        return None


def _build_proxy_url(mode: str) -> str:
    """Build a proxy URL from module defaults for the requested mode."""
    if mode not in DEFAULT_PROXY_URLS:
        raise ValueError("[Proxy] Invalid mode. Use 'dynamic' or 'short'.")
    return DEFAULT_PROXY_URLS[mode]


def get_proxies(mode: str = "dynamic") -> dict:
    """
    获取代理配置
    
    Returns:
        dict: 包含 http 和 https 代理配置的字典
    """
    proxyMeta = _build_proxy_url(mode)

    return {
        'http': proxyMeta,
        'https': proxyMeta,
    }


if __name__ == "__main__":
    for mode in (
      # "dynamic", 
      "short",
    ):
        print(f"[Proxy] Testing mode: {mode}")
        proxies = get_proxies(mode=mode)
        for _ in range(5):
            _test_proxy(proxies)
