"""Run a Mac JARVIS research module on the Windows host.

    python mac\\win_run.py evaluate_stock TICKER [BANKROLL] [PROFILE]

The Mac modules keep their state and caches under the home folder
(~/.swing_pnl_state.json, ~/.price_cache, ~/swing_journal.csv, ...). On this
PC that would scatter files across C:\\Users\\<you>, so this launcher points
"home" at a dedicated folder under the JARVIS data root instead. The Mac
modules themselves are unchanged and still behave exactly as before on the Mac.

Keys come from the PC's JARVIS .env, but only an explicit allow-list of
research keys is loaded, and only their NAMES are ever printed. Broker
credentials are never loaded: the Webull provider finds no credentials in the
redirected home and falls back to the other price sources.

Only read-only research modules may be run. The import closure of each one
was checked on 2026-11-28 and reaches no order-placing module. The Mac's
order-placing code (the Webull SDK executor, the Robinhood sandbox executor,
the paper broker loop) is refused by name, and anything not on the allow-list
is refused too.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

MAC_DIR = Path(__file__).resolve().parent
JARVIS_ROOT = Path(os.environ.get("JARVIS_ROOT", r"C:\Users\you\jarvis"))
MAC_HOME = Path(os.environ.get("JARVIS_MAC_HOME", str(JARVIS_ROOT / "data" / "mac")))
ENV_FILE = Path(os.environ.get("JARVIS_ENV_FILE", str(JARVIS_ROOT / ".env")))

# Read-only research entry points. Each one's import closure was checked to
# reach none of the modules in REFUSED.
ALLOWED = {
    "evaluate_stock",
    "valuation",
    "dcf",
    "market_bias",
    "insider_signal",
    "earnings_revision_engine",
    "swing_scanner",
}
REFUSED = {
    "webull_sdk_execution",
    "sandbox_executor",
    "paper_trader",
    "paper_broker",
    "webull_morning_recheck",
    "webull_premium_check",
}

# PC .env name -> name the Mac modules read. Research keys only.
KEY_MAP = {
    "FINNHUB_API_KEY": "FINNHUB_API_KEY",
    "ALPHAVANTAGE_API_KEY": "ALPHAVANTAGE_API_KEY",
    "TIINGO_API_TOKEN": "TIINGO_API_KEY",
    "TIINGO_API_KEY": "TIINGO_API_KEY",
    "SEC_USER_AGENT": "EDGAR_USER_AGENT",
    "EDGAR_USER_AGENT": "EDGAR_USER_AGENT",
}


def _load_research_keys() -> list[str]:
    """Copy allow-listed keys from the PC .env into os.environ. Returns names only."""
    loaded: list[str] = []
    if not ENV_FILE.is_file():
        return loaded
    for raw in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        target = KEY_MAP.get(name)
        if target and value and target not in os.environ:
            os.environ[target] = value
            loaded.append(target)
    return sorted(set(loaded))


def main(argv: list[str]) -> int:
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        print("allowed modules:", ", ".join(sorted(ALLOWED)))
        return 0
    module = argv[0].removesuffix(".py")
    if module in REFUSED:
        print(f"refused: {module} places or manages orders and may not run on this host.")
        return 2
    if module not in ALLOWED:
        print(f"refused: {module} is not on the read-only allow-list ({', '.join(sorted(ALLOWED))}).")
        return 2

    MAC_HOME.mkdir(parents=True, exist_ok=True)
    # Path.home() and os.path.expanduser() read these on Windows.
    os.environ["USERPROFILE"] = str(MAC_HOME)
    os.environ["HOME"] = str(MAC_HOME)
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    keys = _load_research_keys()
    # stdout, not stderr: PowerShell renders any native stderr line as an error.
    print(f"[win_run] home={MAC_HOME}  keys loaded: {', '.join(keys) if keys else 'none'}")

    sys.path.insert(0, str(MAC_DIR))
    os.chdir(MAC_DIR)
    sys.argv = [str(MAC_DIR / f"{module}.py"), *argv[1:]]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as exc:
        return int(exc.code or 0) if not isinstance(exc.code, str) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
