"""Real brokerage account identifiers — loaded from the environment, never hardcoded.

Set these in ~/.jarvis.env (chmod 600, never committed) or the shell env:

    WEBULL_ACCOUNT_ID=...      # Webull Individual CASH account used for live orders
    RH_SANDBOX_ACCOUNT=...     # Robinhood agentic sandbox, the only RH account orders may hit

An unset value is "", and every order path refuses to run with an empty account,
so a missing config fails closed instead of sending orders to the wrong place.
"""
from __future__ import annotations

import os

ENV_PATH = os.path.expanduser("~/.jarvis.env")


def _load_env(path: str = ENV_PATH) -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing values."""
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
    except FileNotFoundError:
        pass


_load_env()

WEBULL_ACCOUNT_ID: str = os.environ.get("WEBULL_ACCOUNT_ID", "").strip()
RH_SANDBOX_ACCOUNT: str = os.environ.get("RH_SANDBOX_ACCOUNT", "").strip()


def require(value: str, name: str) -> str:
    """Return ``value`` or raise if the account id is not configured."""
    if not value:
        raise RuntimeError(f"{name} is not set (add it to {ENV_PATH})")
    return value
