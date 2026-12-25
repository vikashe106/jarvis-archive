"""H-9d8163cc8e: turn-of-month SPY exposure (family F4). Run ONCE.

    python scripts/test_h_9d8163cc8e.py --smoke   # development years only, mechanics
    python scripts/test_h_9d8163cc8e.py           # the one real run (reads held-out)

Implements the registered prediction exactly (hypothesis_registry.jsonl,
trial #24). Data: data/historical/index_long/SPY.parquet (1993+), and the
Tiingo store for SSO/SPXL (descriptive only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.statistics.bootstrap import (  # noqa: E402
    optimal_block_length,
    resample_indices,
)
from jarvis.storage.bars import BarRepository  # noqa: E402

HYP = "H-9d8163cc8e"
DATA = Path(r"C:\Users\you\jarvis\data")
DEV = (pd.Period("1993-03", "M"), pd.Period("2007-12", "M"))
HELD = (pd.Period("2008-01", "M"), pd.Period("2026-08", "M"))
COST, COST_BASE = 1.3e-4, 21.6e-4
BOOT, DRAWS = 5000, 1000
# Window days relative to the turn: negative = days before month end (-1 = last day).
VARIANTS = {"A": [1, 2, 3], "B": [-1, 1, 2, 3]}
PLACEBO_STARTS = range(5, 13)  # interior start positions from the month's first day


def spy_days() -> pd.DataFrame:
    f = pd.read_parquet(DATA / "historical/index_long/SPY.parquet")
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values("date").reset_index(drop=True)
    f["r"] = (f["close"] + f["div_cash"]) / f["close"].shift(1) - 1
    f["month"] = f["date"].dt.to_period("M")
    f["pos"] = f.groupby("month").cumcount() + 1                      # +1, +2, ...
    f["neg"] = -(f.groupby("month").cumcount(ascending=False) + 1)    # -1 = last day
    return f.dropna(subset=["r"])


def window_mask(f: pd.DataFrame, days: list[int]) -> tuple[pd.Series, pd.Series]:
    """(in-window mask, month the window belongs to). Days before the month end
    belong to the NEXT month's window."""
    pos = [d for d in days if d > 0]
    neg = [d for d in days if d < 0]
    inw = f["pos"].isin(pos) | f["neg"].isin(neg)
    owner = f["month"].where(~f["neg"].isin(neg), f["month"] + 1)
    return inw, owner


def monthly_d(f: pd.DataFrame, days: list[int], cost: float, tom_days: list[int] | None = None) -> pd.Series:
    """d_m = mean net daily return in the window - mean daily return on the
    month's other days (days of any turn-of-month window also excluded)."""
    inw, owner = window_mask(f, days)
    excl = inw.copy()
    if tom_days is not None:
        excl |= window_mask(f, tom_days)[0]
    net = f["r"] - cost / len(days)
    win = net[inw].groupby(owner[inw]).mean()
    other = f["r"][~excl].groupby(f["month"][~excl]).mean()
    return (win - other).dropna()


def boot(x: np.ndarray, seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    bl = max(1, optimal_block_length(x))
    means = np.array([x[resample_indices(len(x), "stationary", bl, rng)].mean() for _ in range(BOOT)])
    return {"mean_bps_per_day": round(float(x.mean()) * 1e4, 3),
            "ci_bps": [round(float(np.percentile(means, 2.5)) * 1e4, 3),
                       round(float(np.percentile(means, 97.5)) * 1e4, 3)],
            "p_one_sided": float((means <= 0).mean()), "months": len(x), "block": bl}


def between(s: pd.Series, span) -> pd.Series:
    return s[(s.index >= span[0]) & (s.index <= span[1])]


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    out, order = {}, sorted(ps, key=ps.get)
    for k, name in enumerate(order):
        if ps[name] <= alpha / (len(order) - k):
            out[name] = True
        else:
            out.update({n: False for n in order[k:]})
            break
    return out


def placebo(f: pd.DataFrame, span, length: int, observed: float) -> dict:
    rng = np.random.default_rng(13)
    tom = sorted({d for days in VARIANTS.values() for d in days})
    by_start = {k: float(between(monthly_d(f, list(range(k, k + length)), COST, tom), span).mean())
                for k in PLACEBO_STARTS}
    draws = np.array([by_start[int(rng.choice(list(PLACEBO_STARTS)))] for _ in range(DRAWS)])
    return {"by_start_bps": {k: round(v * 1e4, 3) for k, v in by_start.items()},
            "null_p95_bps": round(float(np.percentile(draws, 95)) * 1e4, 3),
            "observed_bps": round(observed * 1e4, 3), "p": float((draws >= observed).mean())}


def curve_stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    years = len(r) / 252
    return {"cagr": round(float(eq.iloc[-1] ** (1 / years) - 1), 4),
            "max_dd": round(float((eq / eq.cummax() - 1).min()), 4),
            "exposure": round(float((r != 0).mean()), 3)}


def descriptive(f: pd.DataFrame, span) -> dict:
    inw, owner = window_mask(f, VARIANTS["A"])
    sel = (owner >= span[0]) & (owner <= span[1])
    g = f[sel]
    tom = np.where(inw[sel], g["r"] - np.where(g["pos"] == 1, COST, 0.0), 0.0)
    out = {"spy_buy_hold": curve_stats(g["r"].reset_index(drop=True)),
           "spy_tom_A": curve_stats(pd.Series(tom))}
    repo = BarRepository(DATA / "historical")
    for sym in ("SSO", "SPXL"):
        b = repo.read(sym, adjustment="total_return")
        b = pd.Series(b["adj_close"].to_numpy(), index=pd.to_datetime(b["date"])).pct_change()
        h = f.set_index("date").loc[:, ["pos"]].join(b.rename("lr"), how="inner").dropna()
        h = h[(h.index.to_period("M") >= span[0]) & (h.index.to_period("M") <= span[1])]
        if h.empty:
            continue
        lr = np.where(h["pos"].isin(VARIANTS["A"]), h["lr"], 0.0)
        out[f"{sym.lower()}_tom_A_since_{h.index[0].date()}"] = curve_stats(pd.Series(lr))
        spy = f.set_index("date")["r"].reindex(h.index)
        out[f"spy_buy_hold_since_{h.index[0].date()}"] = curve_stats(spy.reset_index(drop=True))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    f = spy_days()
    res: dict = {"hypothesis": HYP, "mode": "smoke" if a.smoke else "real",
                 "data": f"{f['date'].iloc[0].date()}..{f['date'].iloc[-1].date()}"}
    spans = {"dev": DEV} if a.smoke else {"dev": DEV, "heldout": HELD}
    for name, days in VARIANTS.items():
        for cost_name, cost in (("net", COST), ("baseline_cost", COST_BASE)):
            d = monthly_d(f, days, cost)
            for sname, span in spans.items():
                res.setdefault(sname, {})[f"{name}|{cost_name}"] = boot(between(d, span).to_numpy())
    print(json.dumps(res, indent=1), flush=True)
    key = "dev" if a.smoke else "heldout"
    span = DEV if a.smoke else HELD
    res[f"{key}_placebo"] = {v: placebo(f, span, len(VARIANTS[v]), res[key][f"{v}|net"]["mean_bps_per_day"] / 1e4)
                             for v in VARIANTS}
    if not a.smoke:
        survive = holm({v: res["heldout"][f"{v}|net"]["p_one_sided"] for v in VARIANTS})
        prim = res["heldout"]["A|net"]
        res["falsifier"] = {
            "holm_survivors": [v for v, ok in survive.items() if ok],
            "primary_ci_excludes_zero": bool(prim["ci_bps"][0] > 0),
            "primary_beats_placebo": bool(prim["mean_bps_per_day"] > res["heldout_placebo"]["A"]["null_p95_bps"]),
            "sign_agreement": bool(np.sign(prim["mean_bps_per_day"]) ==
                                   np.sign(res["dev"]["A|net"]["mean_bps_per_day"])),
        }
        fz = res["falsifier"]
        ok = "A" in fz["holm_survivors"] and fz["primary_beats_placebo"] and fz["sign_agreement"]
        res["verdict"] = "SUPPORTED" if ok else ("INCONCLUSIVE" if prim["mean_bps_per_day"] > 0 else "REJECTED")
    res["descriptive"] = descriptive(f, span)
    print(json.dumps({k: res[k] for k in res if k not in ("dev", "heldout")}, indent=1), flush=True)
    out = DATA / f"research/tom/result_{res['mode']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
