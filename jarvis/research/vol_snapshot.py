"""Per-name volatility and tail estimates, by every method in
`jarvis.statistics.volatility`, written nightly for research.

The table answers questions the single 252-day number in `apex.datafeed`
cannot: has this name's volatility just shifted (GARCH 5-day forecast vs the
one-year figure)? Does it cluster at all (ARCH-LM)? How much of its variance
is overnight, where a regular-hours stop cannot act (Yang-Zhang vs Parkinson)?
How wide is the tail, by four methods that disagree?

Research output only. The registered paper experiment's stops still come from
the 252-day figure; changing that is a new, separately registered hypothesis.
Every value carries the bar date it was computed from.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.statistics import volatility as v

__all__ = ["estimates", "write_snapshot"]

ANNUAL = math.sqrt(v.TRADING_DAYS)


def _ann(daily_variance: float | None) -> float | None:
    return math.sqrt(daily_variance) * ANNUAL if daily_variance is not None and daily_variance >= 0 else None


def estimates(frame: pd.DataFrame, *, horizon: int = 5) -> dict:
    """Every estimator on one daily frame read with adjustment="split", adjust_ohlc=True.

    `adj_close` replaces `close` when present: the store keeps raw prices, and a
    raw close across a split is a fictitious -90% day (NVDA 2024-06-10).
    """
    f = frame.copy()
    if "adj_close" in f.columns:
        f["close"] = f["adj_close"]
    f = f.dropna(subset=["close"]).tail(1000)
    closes = f["close"].astype(float).to_numpy()
    r = np.diff(np.log(closes)) if len(closes) > 1 else np.array([])
    out: dict = {"bar_date": str(f["date"].iloc[-1])[:10] if len(f) else None, "n_returns": int(len(r))}
    out["vol_close_252"] = float(np.std(r[-252:], ddof=1) * ANNUAL) if len(r) >= 60 else None
    out["vol_ewma"] = _ann(v.ewma_variance(r[-500:]))
    recent = f.tail(21)
    out["vol_yang_zhang_20"] = _ann(v.yang_zhang(recent))
    out["vol_parkinson_20"] = _ann(v.parkinson(recent))
    g = v.fit_garch11(r[-1000:])
    if g is not None:
        out["vol_garch_h"] = _ann(v.horizon_variance(g, horizon) / horizon)
        out["garch_persistence"] = round(g.persistence, 4)
        out["garch_half_life_days"] = round(g.half_life_days, 1)
        out["vol_garch_long_run"] = _ann(g.long_run_variance)
    else:
        out.update(vol_garch_h=None, garch_persistence=None, garch_half_life_days=None, vol_garch_long_run=None)
    lb = v.ljung_box(r[-500:], 10)
    out["ljung_box_p"] = lb[1] if lb else None
    arch = v.arch_lm(r[-500:] - (r[-500:].mean() if len(r) else 0), 5)
    out["arch_lm_p"] = arch[1] if arch else None
    for method, value in v.var_range(r[-1000:], horizon=horizon, p=0.01).items():
        out[f"var{horizon}d_1pct_{method}"] = value
    base = out["vol_close_252"]
    out["vol_shift"] = (out["vol_garch_h"] / base) if base and out["vol_garch_h"] else None
    return out


def write_snapshot(store: Path, out_dir: Path, symbols: Iterable[str], day: dt.date) -> dict:
    """One row per symbol to out_dir/{day}.parquet. Returns a small report."""
    from jarvis.storage.bars import BarRepository

    repo = BarRepository(store)
    rows, missing = [], 0
    for sym in symbols:
        try:
            frame = repo.read(sym, adjustment="split", adjust_ohlc=True)
        except Exception:
            frame = None
        if frame is None or frame.empty:
            missing += 1
            continue
        try:
            rows.append({"symbol": sym, **estimates(frame)})
        except Exception:
            missing += 1
    if rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(out_dir / f"{day.isoformat()}.parquet", index=False)
    shifted = sum(1 for x in rows if x.get("vol_shift") and x["vol_shift"] > 1.5)
    return {"names": len(rows), "missing": missing, "vol_shift_over_1_5": shifted}
