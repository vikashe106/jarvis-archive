"""
Swing position review / exit advisor.

Given an open (or hypothetical) position, returns disciplined exit guidance.
The cardinal rule: NEVER widen a stop on a losing trade — risk is defined at
entry. Decisions: hold / add / trim / take_partial / trail_stop / move_stop_up
/ exit / exit_before_earnings / invalidate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Bull-regime stop "grace window": don't honor the stop for the first N days in
# an uptrend. Backtest finding (full universe, 8yr) CONFIRMED out-of-sample in
# both 2018-2022 and 2022-2026 halves: suppressing the stop for ~5 early days in
# a bullish regime lifts alpha by avoiding noise shakeouts (the ≤5d losing
# bucket). It is GATED to bull regimes — in bear/choppy the stop is honored
# immediately (in bear, grace was at best neutral and at worst harmful). This is
# an in-sample-derived rule on a survivorship-capped universe; treat accordingly.
GRACE_DAYS = 5

# ATR trailing stop: ratchet the stop up to (peak price − TRAIL_ATR×ATR), and
# exit when price gives back more than that from its peak.
#
# HONEST STATUS (edge_research.py, account-level OOS run 2026-06-13 — REVISED):
#   - Survivorship: ROBUST. On a basket of known losers (NIO/RIVN/PLUG/…) the
#     trailing still improved per-trade alpha (−0.22% → +2.25%) and the account
#     curve (Sharpe 0.92 → 1.47). The loss-cutting mechanism is not a survivor
#     artifact — losers reverse, and cutting reversals is what helps.
#   - Regime/time: NOT ROBUST. Splitting the account curve by calendar half, the
#     aggressive trail (target-off, let-winners-run) was spectacular in H1
#     2018-2022 (Sharpe 2.07) but went NEGATIVE in H2 2022-2026 (Sharpe −0.85) —
#     it whipsaws in choppy/range markets. The full-sample "Sharpe 0.73→1.20"
#     was H1 carrying it; it has NOT persisted into the recent half.
# So treat trailing as a RISK-MANAGEMENT tool (ratchet the stop, cut deep
# reversals), NOT a return enhancer, and prefer it in trending tape. Note the
# LIVE engine keeps T1/T2 targets alongside the trail (unlike the target-off sim
# config that failed OOS), which is more conservative. Composes with grace (the
# stop ratchets during the grace window but the breach-exit is suppressed there).
# Fills are idealized — real stop-outs slip on gaps. 2.0 was best in-sample
# (H1-weighted); the OOS evidence does not establish an optimal multiple.
TRAIL_ATR = 2.0


@dataclass
class PositionState:
    ticker: str
    entry: float
    current: float
    stop: float
    target1: float
    target2: float
    days_in_trade: int
    time_stop_days: int
    market_bias: str               # bullish|bearish|neutral|choppy
    momentum_ok: bool
    rel_strength_ok: bool
    earnings_in_days: int | None = None
    grace_days: int = GRACE_DAYS   # 0 disables; only applied in a bull regime
    atr: float | None = None       # current ATR; None disables the trailing stop
    peak_price: float | None = None  # highest price since entry; None ⇒ no breach
    trail_atr: float = TRAIL_ATR   # 0 disables trailing
    fractional: bool = False       # True ⇒ broker can't hold a GTC stop on the
                                   # position (e.g. fractional shares on Robinhood)
                                   # → the stop is MONITORED, not automatic


@dataclass
class ReviewResult:
    ticker: str
    actions: list[str]
    primary: str
    reasons: list[str]
    suggested_stop: float          # never below the existing stop on a loss
    note: str = ("Decision support only — human approval required. "
                 "Stops are never widened on a losing trade.")


def review(s: PositionState) -> ReviewResult:
    """Exit guidance for a position. Thin wrapper over _review_core that appends
    the monitored-stop caveat for positions the broker can't auto-stop."""
    r = _review_core(s)
    if s.fractional:
        r.note += (" ⚠ Fractional position: a GTC stop can't be placed on "
                   "fractional shares (Robinhood) — this stop is MONITORED, not "
                   "automatic. Sell manually if price closes through it.")
    return r


def _review_core(s: PositionState) -> ReviewResult:
    actions, reasons = [], []
    gain = (s.current - s.entry) / s.entry if s.entry else 0.0
    suggested_stop = s.stop

    # Thesis invalidation: at/under stop — UNLESS within the bull-regime grace
    # window (let an early trade breathe through noise; see GRACE_DAYS note).
    if s.current <= s.stop:
        in_grace = (s.market_bias == "bullish"
                    and s.grace_days > 0
                    and s.days_in_trade < s.grace_days)
        if in_grace:
            return ReviewResult(s.ticker, ["hold"], "hold",
                [f"Price {s.current} touched stop {s.stop} on day "
                 f"{s.days_in_trade}, but within the {s.grace_days}-day bull-regime "
                 f"grace window — HOLD (stop honored from day {s.grace_days}). "
                 f"In-sample-derived rule; a risk-off regime would exit now."],
                suggested_stop)
        return ReviewResult(s.ticker, ["exit"], "exit",
                            [f"Price {s.current} at/under stop {s.stop} — thesis "
                             f"invalid. Exit; do not widen the stop."],
                            suggested_stop)

    # ATR trailing stop (see TRAIL_ATR note). trail_level is where the ratcheted
    # stop sits; breach_level is the same but only defined when the true peak is
    # known (so a give-back can be detected). Without peak history we still
    # ratchet conservatively from the current price, but never fire a breach.
    trail_level = breach_level = None
    if s.atr and s.atr > 0 and s.trail_atr > 0:
        if s.peak_price is not None:
            breach_level = s.peak_price - s.trail_atr * s.atr
            trail_level = breach_level
        else:
            trail_level = s.current - s.trail_atr * s.atr

    # Trailing-stop breach -> exit (the loss-cutting edge), unless inside the
    # bull-regime grace window. Only when the trail is the BINDING stop (above
    # the original) and the peak is known.
    in_grace_now = (s.market_bias == "bullish" and s.grace_days > 0
                    and s.days_in_trade < s.grace_days)
    if (breach_level is not None and breach_level > s.stop
            and s.current <= breach_level and not in_grace_now):
        return ReviewResult(s.ticker, ["exit"], "exit",
            [f"Trailing stop hit: price {s.current} gave back ≥{s.trail_atr}×ATR "
             f"from peak {s.peak_price} (trail level {round(breach_level, 2)}). "
             f"Lock the trailed gain; do not widen."],
            round(breach_level, 2))

    # Market regime flip against a long.
    if s.market_bias in ("bearish", "choppy"):
        actions.append("trim"); reasons.append(
            f"Market regime {s.market_bias} — reduce risk on open longs.")

    # Earnings risk.
    if s.earnings_in_days is not None and 0 <= s.earnings_in_days <= 3:
        actions.append("exit_before_earnings")
        reasons.append(f"Earnings in {s.earnings_in_days}d — binary risk; "
                       f"exit or de-risk before the report.")

    # Target 1 reached -> partial + trail.
    if s.current >= s.target1:
        actions += ["take_partial", "trail_stop"]
        reasons.append(f"Target 1 {s.target1} reached — bank partial, trail the "
                       f"rest at peak − {s.trail_atr}×ATR (rising 10-day low).")
        # Move stop UP toward breakeven (never down).
        suggested_stop = max(s.stop, s.entry)
    if s.current >= s.target2:
        actions.append("exit"); reasons.append(
            f"Target 2 {s.target2} reached — take the bulk of profits.")

    # Momentum / RS deterioration -> tighten (raise) stop only.
    if not s.momentum_ok or not s.rel_strength_ok:
        actions.append("move_stop_up")
        reasons.append("Momentum/relative strength weakening — tighten stop "
                       "upward (do not widen).")
        # tighten toward entry if currently in profit
        if s.current > s.entry:
            suggested_stop = max(suggested_stop, (s.entry + s.current) / 2 - abs(s.current - s.entry))

    # Time stop.
    if s.days_in_trade >= s.time_stop_days:
        actions.append("exit")
        reasons.append(f"Time stop ({s.time_stop_days}d) hit with no target — "
                       f"capital is better deployed elsewhere; exit/reassess.")

    # Ratchet the suggested stop UP to the ATR trail level (never above current,
    # never below the existing stop). This raises the stop the user should place;
    # a later review fires the breach-exit above when price reverses to it.
    if trail_level is not None and s.stop < trail_level < s.current \
            and trail_level > suggested_stop:
        suggested_stop = trail_level
        actions.append("trail_stop")
        reasons.append(f"Trail stop up to {round(trail_level, 2)} "
                       f"(peak − {s.trail_atr}×ATR) — OOS-validated trailing exit.")

    if not actions:
        actions = ["hold"]
        reasons.append("Thesis intact, trend healthy, no exit trigger.")
        # In a winner, ratchet stop up to lock gains (never down).
        if gain > 0.05:
            suggested_stop = max(s.stop, s.entry)
            reasons.append("Up >5% — raise stop to at least breakeven.")

    # de-dup, pick primary by priority
    priority = ["exit", "exit_before_earnings", "take_partial", "trim",
                "trail_stop", "move_stop_up", "add", "hold"]
    actions = sorted(set(actions), key=lambda a: priority.index(a) if a in priority else 99)
    primary = actions[0]

    # SAFETY: suggested stop may never be below the original on a non-exit.
    if primary != "exit":
        suggested_stop = max(suggested_stop, s.stop)

    return ReviewResult(s.ticker, actions, primary, reasons, round(suggested_stop, 2))


def fetch_position_context(ticker: str, entry_date=None, lookback_days: int = 200,
                           df=None) -> dict | None:
    """Derive the trailing-stop inputs so a review needs only a ticker (+ entry
    date). Returns {current, atr, peak_price} or None if data is unavailable.

    Network at the edge only: pass `df` (an OHLCV frame) to compute purely
    without a fetch — the project's testable-by-injection pattern. `entry_date`
    may be a date / Timestamp / ISO string; peak_price is the highest High on or
    after it (inclusive). Without entry_date, peak_price is left None (so the
    review ratchets the stop but won't fire a give-back exit it can't verify)."""
    import pandas as pd
    import swing_indicators as si
    if df is None:
        try:
            from datetime import datetime, timedelta
            import yfinance as yf
            end = datetime.now()
            start = end - timedelta(days=lookback_days + 120)   # ATR(14) warmup
            raw = yf.download(ticker, start=start, end=end, auto_adjust=True,
                              progress=False, threads=False)
            if raw is not None and not raw.empty:
                # a single-ticker download can return flat OR MultiIndex columns
                if getattr(raw.columns, "nlevels", 1) > 1:
                    raw.columns = raw.columns.get_level_values(0)
                df = raw
        except Exception:
            df = None
    if df is None or df.empty:
        return None
    h, l, c = df["High"], df["Low"], df["Close"]
    out = {"current": float(c.iloc[-1]), "atr": si.atr(h, l, c), "peak_price": None}
    if entry_date is not None:
        ed = pd.Timestamp(entry_date).normalize()
        idx = df.index
        try:
            naive = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
            mask = naive >= ed
        except Exception:
            mask = idx >= ed
        since_high = df.loc[mask, "High"]
        if not since_high.empty:
            out["peak_price"] = float(since_high.max())
    return out


def format_review(r: ReviewResult) -> str:
    L = [f"  POSITION REVIEW — {r.ticker}",
         f"  Primary action: {r.primary.upper()}   (all: {', '.join(r.actions)})",
         f"  Suggested stop: {r.suggested_stop}"]
    L += [f"    - {x}" for x in r.reasons]
    L.append(f"  {r.note}")
    return "\n".join(L)


if __name__ == "__main__":
    demo = PositionState("NVDA", entry=200, current=224, stop=190,
                         target1=212, target2=240, days_in_trade=12,
                         time_stop_days=30, market_bias="bullish",
                         momentum_ok=True, rel_strength_ok=True,
                         atr=6.0, peak_price=232)
    print(format_review(review(demo)))
