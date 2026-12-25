#!/usr/bin/env python3
"""
webull_premium_check.py — Webull connection / entitlement / Premium status.

WHY THIS EXISTS
  App Premium / Nasdaq TotalView (in the Webull app) is NOT the same product as
  the OpenAPI "Advanced Quotes" market-data subscription. This module records the
  *separately verified* entitlement of each capability so the rest of Jarvis never
  assumes Python has Level 2 just because the app does.

HOW IT WORKS
  Python here cannot call the Webull MCP (the MCP only runs inside Claude Code,
  and no Webull SDK is installed). So:
    - environment/region/credential presence is read locally (REDACTED), and
    - the entitlement matrix is a registry of *verified live probes* that Claude
      runs via MCP and stamps here. `apply_probe()` lets Claude update a row from a
      fresh MCP response so the matrix never goes stale silently.

  Nothing here places, previews, or mutates any order. Read-only.
"""
from __future__ import annotations
import os, re, datetime
from dataclasses import dataclass, field

ENV_PATH = os.path.expanduser("~/.webull-mcp/.env")
TOKEN_DIR = os.path.expanduser("~/.webull-mcp/conf")

# Phrase that the gated market-data endpoints return when the OpenAPI Advanced
# Quotes subscription is NOT active. Used to auto-classify a probe response.
GATED_MARKER = "Market data requires quotes subscription"

# --------------------------------------------------------------------------- #
# Entitlement registry — VERIFIED LIVE 2026-06-14 (Premium active on app).
#   status: live | gated | unavailable | untested
#   needs_advanced_quotes: True if it requires the OpenAPI quote subscription
# --------------------------------------------------------------------------- #
@dataclass
class Entitlement:
    capability: str
    mcp_tool: str
    status: str
    needs_advanced_quotes: bool
    role: str                 # account | execution | reference | research | market_data | microstructure
    note: str = ""
    last_checked: str = "2026-06-14"


REGISTRY: dict[str, Entitlement] = {e.mcp_tool: e for e in [
    # --- account / execution: LIVE (no quote sub needed) ---
    Entitlement("Account list", "get_account_list", "live", False, "account"),
    Entitlement("Account balance / buying power", "get_account_balance", "live", False, "account"),
    Entitlement("Positions", "get_account_positions", "live", False, "account"),
    Entitlement("Open orders", "get_open_orders", "live", False, "account"),
    Entitlement("Order history / detail", "get_order_history", "live", False, "account"),
    Entitlement("Order PREVIEW", "preview_stock_order", "live", False, "execution",
                "fractional ok; $0 fees observed"),
    Entitlement("Place / cancel / replace order", "place_stock_order", "live", False, "execution",
                "GATED behind confirmation phrase + WEBULL_ENABLE_LIVE_TRADING"),
    # --- reference / research: LIVE (no quote sub needed) ---
    Entitlement("Instrument / security master", "get_instruments", "live", False, "reference",
                "shortable/fractionable/margin reqs"),
    Entitlement("Company profile", "get_company_profile", "live", False, "research"),
    Entitlement("Analyst rating", "get_analyst_rating", "live", False, "research"),
    Entitlement("Analyst target price", "get_analyst_target_price", "live", False, "research"),
    Entitlement("Most active (price+vol+relvol)", "get_most_active", "live", False, "research",
                "carries price/volume/relvol for ranked names; mostly daily fields"),
    Entitlement("Gainers / losers", "get_gainers_losers", "live", False, "research"),
    # --- market data: Advanced Quotes ACTIVATED 2026-06-14 ~22:50 ET (verified live,
    #     both MCP + SDK). still flagged needs_advanced_quotes=True so a lapse is visible. ---
    Entitlement("Stock snapshot (price)", "get_stock_snapshot", "live", True, "market_data",
                "Advanced Quotes active 2026-06-14"),
    Entitlement("Real-time bid/ask + depth (L2)", "get_stock_quotes", "live", True, "microstructure",
                "L2 order book live; spreads meaningful only during RTH"),
    Entitlement("OHLCV bars", "get_stock_bars", "live", True, "market_data"),
    Entitlement("OHLCV bars (single)", "get_stock_bars_single", "live", True, "market_data"),
    Entitlement("Tick / time & sales", "get_stock_tick", "live", True, "microstructure"),
    Entitlement("Large-order footprint / order flow", "get_stock_footprint", "live", True, "microstructure",
                "SDK get_footprint needs a timespan arg (e.g. M1)"),
    Entitlement("NOII auction imbalance", "get_stock_noii_snapshot", "live", True, "microstructure",
                "auction imbalance; meaningful 9:28-9:30 / 3:50-4:00 ET"),
    # --- not exposed at all ---
    Entitlement("News", "(none)", "unavailable", False, "research",
                "no news tool in Webull MCP — desktop-only; use yfinance/AV fallback"),
]}


@dataclass
class PremiumStatus:
    connected_env: dict
    creds_present: bool
    region: str
    environment: str
    advanced_quotes_active: bool
    live_trading_enabled: bool
    entitlements: dict
    caveats: list = field(default_factory=list)


def _read_env_redacted() -> dict:
    out = {"region": "?", "environment": "?", "creds_present": False, "secret_tail": None}
    try:
        for line in open(ENV_PATH):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().upper(); v = v.strip()
            if k == "WEBULL_REGION_ID":
                out["region"] = v
            elif k == "WEBULL_ENVIRONMENT":
                out["environment"] = v
            elif k in ("WEBULL_APP_KEY", "WEBULL_APP_SECRET", "WEBULL_API_KEY"):
                out["creds_present"] = True
                # never expose the secret — only a masked tail for identity
                out["secret_tail"] = ("…" + v[-4:]) if len(v) >= 4 else "set"
    except FileNotFoundError:
        out["caveat"] = f"env not found at {ENV_PATH}"
    return out


def apply_probe(mcp_tool: str, resp) -> str:
    """Re-classify a registry row from a fresh MCP response (text or dict).
    Returns the new status. Lets Claude keep the matrix honest after a probe."""
    text = resp if isinstance(resp, str) else (resp or {}).get("result", "") if isinstance(resp, dict) else ""
    ent = REGISTRY.get(mcp_tool)
    if ent is None:
        return "unknown_tool"
    if GATED_MARKER.lower() in (text or "").lower():
        ent.status = "gated"
    elif text and "no data available" in text.lower():
        ent.status = "live"   # reachable, just empty
    elif text:
        ent.status = "live"
    ent.last_checked = datetime.date.today().isoformat()
    return ent.status


def advanced_quotes_active() -> bool:
    """True only if at least one quote-gated capability is currently live."""
    return any(e.status == "live" and e.needs_advanced_quotes for e in REGISTRY.values())


def check() -> PremiumStatus:
    env = _read_env_redacted()
    live_trading = os.environ.get("WEBULL_ENABLE_LIVE_TRADING", "false").lower() == "true"
    caveats = [
        "App Premium / Nasdaq TotalView != OpenAPI Advanced Quotes — verified separately.",
        "Python cannot call the Webull MCP directly; entitlements are Claude-probed via MCP.",
    ]
    if env.get("caveat"):
        caveats.append(env["caveat"])
    return PremiumStatus(
        connected_env=env,
        creds_present=env["creds_present"],
        region=env["region"],
        environment=env["environment"],
        advanced_quotes_active=advanced_quotes_active(),
        live_trading_enabled=live_trading,
        entitlements={t: e.status for t, e in REGISTRY.items()},
        caveats=caveats,
    )


def format_status(s: PremiumStatus) -> str:
    L = ["=" * 64, "  WEBULL PREMIUM / ENTITLEMENT CHECK", "=" * 64]
    L.append(f"  Region: {s.region}   Env: {s.environment}   "
             f"Creds: {'present' if s.creds_present else 'MISSING'} "
             f"({s.connected_env.get('secret_tail') or '-'})")
    L.append(f"  OpenAPI Advanced Quotes ACTIVE: {s.advanced_quotes_active}   "
             f"Live trading enabled: {s.live_trading_enabled}")
    L.append("  " + "-" * 60)
    by_role: dict[str, list] = {}
    for e in REGISTRY.values():
        by_role.setdefault(e.role, []).append(e)
    order = ["account", "execution", "reference", "research", "market_data", "microstructure"]
    icon = {"live": "✅", "gated": "⛔", "unavailable": "❌", "untested": "❓"}
    for role in order:
        for e in by_role.get(role, []):
            aq = " (needs Advanced Quotes)" if e.needs_advanced_quotes else ""
            L.append(f"  {icon.get(e.status,'?')} {e.status:11} [{role:13}] {e.capability}{aq}")
            if e.note:
                L.append(f"        ↳ {e.note}")
    L.append("  " + "-" * 60)
    for c in s.caveats:
        L.append(f"  ⓘ {c}")
    L.append("=" * 64)
    return "\n".join(L)


if __name__ == "__main__":
    print(format_status(check()))
