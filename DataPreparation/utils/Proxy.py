"""
小象代理的隧道代理（动态转发）
https://www.xiaoxiangdaili.com/tunnel-dynamic
"""

import os
import yaml
import requests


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


def get_proxies(mode: str = "dynamic") -> dict:
    """
    获取代理配置
    
    Returns:
        dict: 包含 http 和 https 代理配置的字典
    """
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config.yml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    proxy_key_map = {
        "dynamic": "proxy_dynamic",
        "short": "proxy_short",
    }
    if mode not in proxy_key_map:
        raise ValueError("[Proxy] Invalid mode. Use 'dynamic' or 'short'.")

    proxy_config = config[proxy_key_map[mode]]
    PROXY_HOST = proxy_config['host']
    PROXY_PORT = proxy_config['port']
    PROXY_USERNAME = proxy_config['username']
    PROXY_PWD = proxy_config['password']
    
    proxyMeta = "http://%(user)s:%(pass)s@%(host)s:%(port)s" % {
        "host": PROXY_HOST,
        "port": PROXY_PORT,
        "user": PROXY_USERNAME,
        "pass": PROXY_PWD,
    }
    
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