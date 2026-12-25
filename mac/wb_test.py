import os, re

def load_env(path=os.path.expanduser("~/.webull-mcp/.env")):
    env = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env

env = load_env()
APP_KEY = env["WEBULL_APP_KEY"]
APP_SECRET = env["WEBULL_APP_SECRET"]

from webull.core.client import ApiClient
from webull.trade.trade_client import TradeClient

api_client = ApiClient(APP_KEY, APP_SECRET, "us",
                       token_check_duration_seconds=2,
                       token_check_interval_seconds=1,
                       auto_retry=False)

trade_client = TradeClient(api_client)
res = trade_client.account_v2.get_account_list()
print(res.json())
