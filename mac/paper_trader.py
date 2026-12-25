#!/usr/bin/env python3
"""
paper_trader.py — FULLY AUTONOMOUS paper strategy (no human approval).

This is allowed to run hands-off precisely because it is sandboxed:
it routes ONLY to paper_broker.PaperBroker (sim) and can never touch the live
Webull account. One run_tick() per invocation → drive it from launchd/cron during
market hours for continuous automation.

Strategy v1 (stocks, long-only swing):
  - exits first: stop hit / target hit / time stop on open paper positions
  - entries: top swing_scanner PROPOSE candidates, risk-sized, ATR stop + 2R target
  - news gate: skip a fresh strongly-negative headline
Quotes are live Webull (SDK, real-time). Options supported by the broker but the
autonomous selection logic is a separate next module (documented, not faked).
"""
from __future__ import annotations
import os, json, datetime, warnings
warnings.filterwarnings("ignore")

import paper_broker as pb

PLANS_PATH = os.path.expanduser("~/.paper_plans.json")
os.environ.setdefault("WEBULL_OPENAPI_TOKEN_DIR", os.path.expanduser("~/.webull-mcp/conf"))

# --- autonomous config: AGGRESSIVE INTRADAY DAY-TRADE (riskier than the real book) ---
# This is paper (sim, isolated) so it runs hotter than the live account on purpose.
MAX_POSITIONS = 8
RISK_PER_TRADE = 0.02           # 2% equity at risk/name (vs 1% swing)
MAX_POSITION_PCT = 0.18         # cap any one name at 18% of equity (room to rotate)
CASH_BUFFER = 0.05              # keep ~5% cash for intraday opportunities
TARGET_R = 1.5                  # take profit at 1.5R intraday
TRAIL_AFTER_R = 1.0             # move stop to ~breakeven after +1R
ATR_STOP_MULT = 1.0             # tight intraday stop (1x M5 ATR)
RVOL_MIN = 1.5                  # require unusual volume for a momentum entry
RSI_MAX = 80                    # don't chase blow-off tops
EOD_FLATTEN_MIN = 15 * 60 + 55  # 15:55 ET — close everything (no overnight risk)
NO_NEW_AFTER_MIN = 15 * 60 + 30 # stop opening new trades after 15:30
NEWS_GATE = True
NEWS_FRESH_MIN = 180
NEWS_NEG = -0.15
UNIVERSE_TOP = 25               # momentum movers to consider each tick


def quote(symbol: str) -> dict | None:
    """Live Webull quote: {last, bid, ask} (real-time via SDK). None if unavailable."""
    try:
        import webull_sdk_provider as sdk
        s = sdk.snapshot(symbol)
        if not s.ok or not s.data or not s.data.get("price"):
            return None
        out = {"last": s.data["price"]}
        q = sdk.quotes(symbol)
        if q.ok and q.data and q.data.get("bids") and q.data.get("asks"):
            out["bid"] = float(q.data["bids"][0]["price"])
            out["ask"] = float(q.data["asks"][0]["price"])
        return out
    except Exception:
        return None


def _load_plans() -> dict:
    try:
        return json.load(open(PLANS_PATH))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_plans(p: dict):
    json.dump(p, open(PLANS_PATH, "w"), indent=2, default=str)


def _fresh_negative_news(symbol: str) -> bool:
    if not NEWS_GATE:
        return False
    try:
        import news_feed
        r = news_feed.get_news(symbol, limit=8)
        for it in r.items:
            if (it.age_min is not None and it.age_min <= NEWS_FRESH_MIN
                    and it.sentiment_score is not None and it.sentiment_score <= NEWS_NEG):
                return True
    except Exception:
        pass
    return False


def _now_min(now=None) -> int:
    now = now or datetime.datetime.now()
    return now.hour * 60 + now.minute


def intraday_levels(symbol: str, last: float):
    """Tight intraday stop/target from M5 ATR. Returns (stop, target, atr) or None."""
    try:
        import webull_sdk_provider as sdk, webull_technical_indicators as ti
        df = sdk.bars_df(symbol, "M5", 80)
        if df is None or len(df) < 20:
            return None
        atr = float(ti.atr(df).iloc[-1])
        if not atr or atr <= 0:
            return None
        return (round(last - ATR_STOP_MULT * atr, 2),
                round(last + TARGET_R * ATR_STOP_MULT * atr, 2), atr)
    except Exception:
        return None


def intraday_candidates(limit: int = UNIVERSE_TOP) -> list[dict]:
    """Long momentum movers from the live Webull universe, EV-ranked.
    EV proxy = unusual volume + intraday change (positive only)."""
    try:
        import webull_universe_scan as wu
        rows = wu.scan(top=limit)["kept"]
    except Exception:
        rows = []
    out = []
    for r in rows:
        sym, chg, rv = r.get("symbol"), r.get("change_ratio") or 0, r.get("relvol_10d") or 0
        if not sym or rv < RVOL_MIN or chg <= 0:      # long momentum + unusual volume
            continue
        out.append({"symbol": sym, "rvol": rv, "change": chg, "ev": rv * 2 + chg * 10})
    out.sort(key=lambda x: x["ev"], reverse=True)
    return out


def run_tick(broker: pb.PaperBroker, log=print) -> dict:
    now = datetime.datetime.now()
    nm = _now_min(now)
    eod = nm >= EOD_FLATTEN_MIN
    plans = _load_plans()
    actions = []

    # 1) MANAGE / EXIT open positions (stop / target / trail / EOD flatten)
    for sym in list(broker.positions):
        q = quote(sym)
        if not q:
            continue
        px = q["last"]; plan = plans.get(sym, {})
        entry = plan.get("entry", px); stop = plan.get("stop"); tgt = plan.get("target")
        r0 = plan.get("r", 0); reason = None
        if eod:
            reason = "EOD flatten"
        elif stop and px <= stop:
            reason = f"stop @ {px:.2f}"
        elif tgt and px >= tgt:
            reason = f"target @ {px:.2f}"
        elif r0 and stop is not None and (px - entry) >= TRAIL_AFTER_R * r0:
            new_stop = round(entry + 0.1 * r0, 2)     # lock ~breakeven after +1R
            if new_stop > stop:
                plan["stop"] = new_stop; plans[sym] = plan
                actions.append(f"TRAIL {sym} stop→{new_stop}")
        if reason:
            held = broker.positions[sym].qty
            f = broker.place_order(sym, "SELL", held, order_type="MARKET", price_quote=q)
            actions.append(f"EXIT {sym} {held}@{f.price:.2f} ({reason})")
            plans.pop(sym, None)

    # 2) ENTRIES — intraday momentum, positive EV, until the no-new cutoff
    room = MAX_POSITIONS - len(broker.positions)
    if not eod and nm < NO_NEW_AFTER_MIN and room > 0:
        equity = broker.equity({})
        for cand in intraday_candidates():
            if room <= 0:
                break
            sym = cand["symbol"]
            if sym in broker.positions:
                continue
            if _fresh_negative_news(sym):
                actions.append(f"SKIP {sym} — fresh negative news"); continue
            q = quote(sym)
            if not q:
                continue
            # technical confirm: not overbought
            try:
                import webull_sdk_provider as sdk, webull_technical_indicators as ti
                df = sdk.bars_df(sym, "M5", 80)
                snap = ti.technical_snapshot(df, sym, "webull") if df is not None else None
                if snap and snap.indicators.get("rsi14") and snap.indicators["rsi14"] > RSI_MAX:
                    actions.append(f"SKIP {sym} — RSI {snap.indicators['rsi14']:.0f} overbought"); continue
            except Exception:
                pass
            lv = intraday_levels(sym, q["last"])
            if not lv:
                continue
            stop, target, atr = lv
            rps = q["last"] - stop
            if rps <= 0:
                continue
            qty = round((equity * RISK_PER_TRADE) / rps, 4)
            cap = equity * MAX_POSITION_PCT                  # per-name notional cap
            if qty * q["last"] > cap:
                qty = round(cap / q["last"], 4)
            avail = broker.cash - equity * CASH_BUFFER       # keep rotation cash
            if qty * q["last"] > avail:
                qty = round(max(0.0, avail) / q["last"] * 0.99, 4)
            if qty <= 0:
                continue
            f = broker.place_order(sym, "BUY", qty, order_type="MARKET", price_quote=q)
            if f.status == "filled":
                plans[sym] = {"entry": f.price, "stop": stop, "target": target,
                              "r": round(f.price - stop, 4), "opened": now.isoformat(),
                              "rvol": cand["rvol"]}
                actions.append(f"ENTER {sym} {qty}@{f.price:.2f} stop {stop} tgt {target} "
                               f"rvol{cand['rvol']:.1f}")
                room -= 1

    _save_plans(plans)
    quotes = {s: (quote(s) or {}) for s in broker.positions}
    summ = broker.summary(quotes)
    for a in actions:
        log("  " + a)
    log(f"  PAPER equity ${summ['equity']:.2f} cash ${summ['cash']:.2f} "
        f"realized ${summ['realized_pnl']:.2f} unrl ${summ['unrealized_pnl']:.2f} "
        f"pos {len(broker.positions)}{' [EOD FLAT]' if eod else ''}")
    return summ


def is_rth(now: datetime.datetime | None = None) -> bool:
    """US regular trading hours, Mon-Fri 9:30-16:00 ET (host is ET)."""
    now = now or datetime.datetime.now()
    if now.weekday() >= 5:
        return False
    t = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= t <= 16 * 60


if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv
    now = datetime.datetime.now()
    if not force and not is_rth(now):
        print(f"[{now:%Y-%m-%d %H:%M}] market closed — paper trader idle (use --force to tick anyway)")
        sys.exit(0)
    broker = pb.PaperBroker(starting_cash=100_000.0)
    print(f"=== PAPER TRADER tick {now:%Y-%m-%d %H:%M} "
          f"(account {broker.account_id}, AUTONOMOUS, sim-only) ===")
    run_tick(broker)
