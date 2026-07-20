"""Load Xiaoxiang proxy settings from module-level default values."""

import requests
from fake_useragent import UserAgent


DEFAULT_PROXY_URLS = {
    "dynamic": (
        "http://1362372820558303232:uE8kb07X@http-dynamic-S02.xiaoxiangdaili.com:10030"
    ),
    "short": (
        "http://1362083351628238848:tXGaoQSX@http-short.xiaoxiangdaili.com:10010"
    ),
}

TEST_URL = "https://allergen.org"
# TEST_URL = "https://baidu.com"
UA = UserAgent()


def get_proxies(mode: str = "dynamic") -> dict:
    """
    获取代理配置

    Returns:
        dict: 包含 http 和 https 代理配置的字典
    """
    if mode not in DEFAULT_PROXY_URLS:
        raise ValueError("[Proxy] Invalid mode. Use 'dynamic' or 'short'.")

    proxyMeta = DEFAULT_PROXY_URLS[mode]

    return {
        "http": proxyMeta,
        "https": proxyMeta,
    }


if __name__ == "__main__":
    for mode in (
        "dynamic",
        # "short",
    ):
        print(f"[Proxy] Testing mode: {mode}")
        proxies = get_proxies(mode=mode)
        for _ in range(5):
            try:
                headers = {"User-Agent": UA.random}
                response = requests.get(
                    TEST_URL,
                    proxies=proxies,
                    timeout=30,
                    headers=headers,
                )
                if response.status_code == 200:
                    # print(response.text)
                    print("[Proxy] Proxy test successful (returned 200)")
                else:
                    print("[Proxy] Proxy test failed")
            except Exception as e:
                print(f"[Proxy] Proxy test failed: {e}")
