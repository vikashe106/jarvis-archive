"""H-ac7f073b6c: APEX top-10 under the paper book's triple barrier. Run ONCE.

    .\\.venv\\Scripts\\python.exe scripts\\test_h_ac7f073b6c.py --data-root C:\\Users\\you\\jarvis\\data

Implements the registered prediction exactly (hypothesis_registry.jsonl,
H-ac7f073b6c, registered 2026-09-23T20:48:02Z). Nothing here is a parameter to
tune: every number below is quoted from the registration.

Point-in-time discipline. The deployed scan reads `price_metrics`, which uses a
symbol's ENTIRE bar history, and `betas.json`, computed today. Both would leak
the future into a historical ranking, so this script rebuilds price, 200-day
average, volatility and beta from bars dated on or before each month end.

Outcomes for EVERY eligible name on every date are computed once, the same
barrier rules applied to each. The APEX picks, the random-draw placebo and the
equal-weight universe benchmark are then all read off that one table, so the
three can only differ in WHICH names they hold -- which is the claim under test.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HYPOTHESIS = "H-ac7f073b6c"
TOP_N = 10
MAX_SESSIONS = 20
ROUND_TRIP = 0.00216
DEV_END = pd.Timestamp("2022-12-31")
HELDOUT_START = pd.Timestamp("2023-02-01")   # one-month embargo after DEV_END
HELDOUT_END = pd.Timestamp("2026-07-31")
PLACEBO_DRAWS = 1000
MIN_HELDOUT_TRADES = 150
MIN_NET_EXCESS = 0.0005                       # +5 bps
MAX_PRICE_LAG_DAYS = 7                        # a name must have traded near the rank date
KNOWN_MULTICLASS = {"IBKR", "KNTK", "EE", "HG"}  # counted, never removed


def load_bars(root: Path, symbol: str) -> pd.DataFrame | None:
    from jarvis.storage.bars import BarRepository

    try:
        f = BarRepository(root).read(symbol, adjustment="split", adjust_ohlc=True)
    except Exception:
        return None
    if f is None or f.empty or not {"open", "high", "low"}.issubset(f.columns):
        return None
    f = f[["date", "open", "high", "low", "adj_close"]].dropna()
    f["date"] = pd.to_datetime(f["date"])
    return f.set_index("date").sort_index()


def pit_metrics(bars: pd.DataFrame, asof: pd.Timestamp, spy_ret: pd.Series) -> dict | None:
    """price, sma_200, volatility, beta from bars dated <= asof only."""
    past = bars.loc[:asof, "adj_close"]
    if len(past) < 200 or (asof - past.index[-1]).days > MAX_PRICE_LAG_DAYS:
        return None
    rets = np.log(past / past.shift(1)).dropna().tail(252)
    if len(rets) < 60:
        return None
    out = {
        "price": float(past.iloc[-1]),
        "sma_200": float(past.tail(200).mean()),
        "volatility": float(rets.std() * math.sqrt(252)),
    }
    joined = pd.concat([rets, spy_ret], axis=1, join="inner").dropna()
    if len(joined) >= 60 and joined.iloc[:, 1].var() > 0:
        out["beta"] = float(joined.cov().iloc[0, 1] / joined.iloc[:, 1].var())
    return out


def barrier_outcome(bars: pd.DataFrame, asof: pd.Timestamp, volatility: float):
    """Enter at the next session's open; exit at stop, target or 20 sessions.

    Daily bars cannot order a stop and a target touched on the same day; the
    stop is assumed first, the conservative reading. A gap through a barrier
    fills at the open, not at the barrier.
    """
    from jarvis.apex.exits import ExitPolicy, plan_exit

    path = bars.loc[bars.index > asof].head(MAX_SESSIONS)
    if len(path) < MAX_SESSIONS:
        return None
    entry = float(path["open"].iloc[0])
    levels = plan_exit("X", entry=entry, volatility=volatility, policy=ExitPolicy())
    if levels is None:
        return None
    for i, (day, bar) in enumerate(path.iterrows()):
        o, h, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
        if lo <= levels.stop:
            return entry, (min(o, levels.stop) if i else levels.stop), "stop", path.index[0], day
        if h >= levels.target:
            return entry, (max(o, levels.target) if i else levels.target), "target", path.index[0], day
    last = path.index[-1]
    return entry, float(path["adj_close"].iloc[-1]), "time", path.index[0], last


def stationary_ci(x: np.ndarray) -> tuple[float, float]:
    from jarvis.statistics.bootstrap import bootstrap_statistic, mean_statistic

    r = bootstrap_statistic(x, mean_statistic, method="stationary", interval="bca")
    return float(r.lower), float(r.upper)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", type=int, default=0,
                        help="mechanics check on N symbols; prints NO held-out statistics")
    args = parser.parse_args()

    from jarvis.apex.scan import score_row

    panel = pd.read_parquet(args.data_root / "panels/fundamental_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.drop(columns=[c for c in ("forward", "bench_forward") if c in panel])
    prices_root = args.data_root / "historical"

    spy = load_bars(prices_root, "SPY")
    spy_ret = np.log(spy["adj_close"] / spy["adj_close"].shift(1)).dropna()

    print(f"{HYPOTHESIS}: {panel.date.nunique()} dates, {panel.symbol.nunique()} symbols")
    rows_out = []
    symbols = sorted(panel.symbol.unique())
    if args.smoke:
        symbols = symbols[:: max(1, len(symbols) // args.smoke)][: args.smoke]
    for k, symbol in enumerate(symbols):
        if k % 200 == 0:
            print(f"  {k}/{len(symbols)} symbols", flush=True)
        bars = load_bars(prices_root, symbol)
        if bars is None:
            continue
        for record in panel[panel.symbol == symbol].to_dict("records"):
            asof = record["date"]
            metrics = pit_metrics(bars, asof, spy_ret.loc[:asof].tail(252))
            if metrics is None:
                continue
            scored = score_row(symbol, {**record, **metrics})
            if not scored.scored:
                continue
            outcome = barrier_outcome(bars, asof, metrics["volatility"])
            if outcome is None:
                continue
            entry, exit_, barrier, d0, d1 = outcome
            spy_path = spy.loc[d0:d1]
            if spy_path.empty:
                continue
            spy_r = float(spy_path["adj_close"].iloc[-1] / spy_path["open"].iloc[0] - 1)
            net = exit_ / entry - 1 - ROUND_TRIP
            rows_out.append({
                "date": asof, "symbol": symbol, "conviction": float(scored.composite),
                "barrier": barrier, "net": net, "spy": spy_r, "excess": net - spy_r,
                "entry_date": d0,
            })

    table = pd.DataFrame(rows_out)
    if args.smoke:
        # Mechanics only. The held-out window is read ONCE, in the full run.
        dev_rows = table[table.date <= DEV_END]
        print("SMOKE (development rows only):", len(dev_rows), "rows")
        print(dev_rows["barrier"].value_counts().to_string())
        print(dev_rows[["net", "spy", "excess"]].describe().round(4).to_string())
        print(dev_rows.head(5).to_string())
        return 0
    table["rank"] = table.groupby("date")["conviction"].rank(ascending=False, method="first")
    picks = table[table["rank"] <= TOP_N]

    def window(frame, lo=None, hi=None):
        f = frame
        if lo is not None:
            f = f[f.date >= lo]
        if hi is not None:
            f = f[f.date <= hi]
        return f

    dev, held = window(picks, hi=DEV_END), window(picks, HELDOUT_START, HELDOUT_END)
    uni_held = window(table, HELDOUT_START, HELDOUT_END)

    held_sorted = held.sort_values("entry_date")
    x = held_sorted["excess"].to_numpy()
    ci = stationary_ci(x) if len(x) >= 8 else (float("nan"), float("nan"))
    mean_held, mean_dev = float(x.mean()), float(dev["excess"].mean())

    rng = np.random.default_rng(20260923)
    by_date = {d: g["excess"].to_numpy() for d, g in uni_held.groupby("date")}
    placebo = np.empty(PLACEBO_DRAWS)
    for i in range(PLACEBO_DRAWS):
        draws = [rng.choice(v, size=min(TOP_N, len(v)), replace=False) for v in by_date.values()]
        placebo[i] = np.concatenate(draws).mean()
    p95 = float(np.quantile(placebo, 0.95))
    placebo_p = float((placebo >= mean_held).mean())
    ew_mean = float(uni_held["excess"].mean())

    checks = {
        "ci_excludes_zero": bool(ci[0] > 0),
        "min_net_excess_5bps": bool(mean_held >= MIN_NET_EXCESS),
        "min_trades_150": bool(len(held) >= MIN_HELDOUT_TRADES),
        "beats_placebo_p95": bool(mean_held > p95),
        "beats_spy_and_ew_universe": bool(ci[0] > 0 and mean_held > ew_mean),
        "sign_agreement": bool(np.sign(mean_held) == np.sign(mean_dev)),
    }
    result = {
        "hypothesis": HYPOTHESIS,
        "heldout": {
            "trades": int(len(held)), "dates": int(held.date.nunique()),
            "mean_net_excess_bps": round(mean_held * 1e4, 2),
            "ci95_bps": [round(ci[0] * 1e4, 2), round(ci[1] * 1e4, 2)],
            "mean_net_return_bps": round(float(held["net"].mean()) * 1e4, 2),
            "win_rate_vs_spy": round(float((held["excess"] > 0).mean()), 4),
            "barriers": held["barrier"].value_counts().to_dict(),
            "multiclass_picks": int(held.symbol.isin(KNOWN_MULTICLASS).sum()),
        },
        "development": {
            "trades": int(len(dev)), "mean_net_excess_bps": round(mean_dev * 1e4, 2),
            "barriers": dev["barrier"].value_counts().to_dict(),
        },
        "placebo": {"draws": PLACEBO_DRAWS, "mean_bps": round(float(placebo.mean()) * 1e4, 2),
                    "p95_bps": round(p95 * 1e4, 2), "p_value": round(placebo_p, 4)},
        "ew_universe_heldout_mean_excess_bps": round(ew_mean * 1e4, 2),
        "eligible_rows": int(len(table)),
        "checks": checks,
        "verdict": "SUPPORTED" if all(checks.values()) else "REJECTED",
        "survivorship": ("panel is survivor-biased: 1259 names in 2016 growing to 2253, only 76 "
                         "of 2399 ever exit; inflates excess vs SPY, affects the placebo far less"),
        "run_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    out = args.out or (args.data_root / "research" / "h_ac7f073b6c.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
