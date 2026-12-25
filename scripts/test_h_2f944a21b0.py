"""H-2f944a21b0: opportunistic insider purchase clusters (family F2). Run ONCE.

    python scripts/test_h_2f944a21b0.py --smoke   # development years only, mechanics
    python scripts/test_h_2f944a21b0.py           # the one real run (reads held-out)

Implements the registered prediction exactly (hypothesis_registry.jsonl,
trial #23). Inputs: C:\\Users\\you\\jarvis\\data\\research\\form345\\open_market.parquet
(scripts/pull_form345.py) and the local Tiingo daily store. Writes the result
to data\\research\\form345\\result_<mode>.json; recording is a separate step.
"""

from __future__ import annotations

import argparse
import glob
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

HYP = "H-2f944a21b0"
DATA = Path(r"C:\Users\you\jarvis\data")
OUT = DATA / "research/form345"
DEV_START, DEV_END, HELD_START = pd.Timestamp("2016-04-01"), pd.Timestamp("2020-12-31"), pd.Timestamp("2021-01-01")
WINDOW = 10          # trading days spanned by a cluster's transaction dates
MIN_VALUE = 100_000
HOLD = 20
COST, COST_HIGH = 21.6e-4, 40e-4
DRAWS, BOOT = 1000, 5000
REPO_BARS = BarRepository(DATA / "historical")


# ------------------------------------------------------------------ insider events
def load_trades() -> pd.DataFrame:
    df = pd.read_parquet(OUT / "open_market.parquet")
    df = df.dropna(subset=["TRANS_DATE", "FILING_DATE", "RPTOWNERCIK", "ISSUERCIK"])
    df["value"] = df["TRANS_SHARES"] * df["TRANS_PRICEPERSHARE"]
    return df


def routine_flags(df: pd.DataFrame) -> pd.Series:
    """True where the insider traded (P or S) in the same calendar month in each
    of the three prior calendar years."""
    ym = set(zip(df["RPTOWNERCIK"], df["TRANS_DATE"].dt.year, df["TRANS_DATE"].dt.month, strict=True))
    return pd.Series([all((o, y - k, m) in ym for k in (1, 2, 3)) for o, y, m in
                      zip(df["RPTOWNERCIK"], df["TRANS_DATE"].dt.year, df["TRANS_DATE"].dt.month, strict=True)],
                     index=df.index)


def purchases(df: pd.DataFrame) -> pd.DataFrame:
    p = df[(df["TRANS_CODE"] == "P") & (df["TRANS_ACQUIRED_DISP_CD"] == "A") & (df["value"] > 0)]
    p = p[~p["AFF10B5ONE"].astype(str).str.strip().str.lower().isin(["1", "true"])]
    return p.copy()


def find_events(p: pd.DataFrame, cal: pd.DatetimeIndex, *, cluster: bool) -> pd.DataFrame:
    """One row per event: issuer, public (filing) date, window stats.

    Cluster: >=2 distinct owners, transaction dates within WINDOW trading days,
    total >= MIN_VALUE, dated when the last qualifying filing is public.
    Single (descriptive): any one purchase >= MIN_VALUE by one owner."""
    p = p.assign(tidx=cal.searchsorted(p["TRANS_DATE"].values))
    out = []
    for issuer, g in p.groupby("ISSUERCIK", sort=False):
        g = g.sort_values(["FILING_DATE", "tidx"])
        t, f = g["tidx"].to_numpy(), g["FILING_DATE"].to_numpy()
        o, v = g["RPTOWNERCIK"].to_numpy(), g["value"].to_numpy()
        for fdate in np.unique(f):
            known, hit = f <= fdate, None
            for k in np.flatnonzero(f == fdate):
                if not cluster:
                    if v[k] >= MIN_VALUE:
                        hit = np.array([k])
                        break
                    continue
                for start in range(t[k] - WINDOW + 1, t[k] + 1):
                    m = known & (t >= start) & (t <= start + WINDOW - 1)
                    if len(set(o[m])) >= 2 and v[m].sum() >= MIN_VALUE:
                        hit = np.flatnonzero(m)
                        break
                if hit is not None:
                    break
            if hit is not None:
                w = g.iloc[hit]
                out.append({"issuer": issuer, "public": pd.Timestamp(fdate),
                            "symbol": _symbol(w["ISSUERTRADINGSYMBOL"]), "trans_date": w["TRANS_DATE"].max(),
                            "trans_price": float(w["TRANS_PRICEPERSHARE"].median()),
                            "owners": int(w["RPTOWNERCIK"].nunique()), "value": float(w["value"].sum())})
    return pd.DataFrame(out)


def _symbol(s: pd.Series) -> str | None:
    s = s.dropna().astype(str).str.strip().str.upper().str.replace(r"[./]", "-", regex=True)
    s = s[s.str.len() > 0]
    return s.mode().iloc[0] if len(s) else None


# ------------------------------------------------------------------ prices
_BARS: dict[str, pd.DataFrame | None] = {}


def bars(sym: str) -> pd.DataFrame | None:
    if sym not in _BARS:
        try:
            f = REPO_BARS.read(sym, adjustment="total_return", adjust_ohlc=True)
            raw = REPO_BARS.read(sym, adjustment="none")
            f = f.assign(date=pd.to_datetime(f["date"]), raw_close=raw["close"].to_numpy())
            _BARS[sym] = f.set_index("date")[["open", "close", "raw_close"]]
        except Exception:
            _BARS[sym] = None
    return _BARS[sym]


def window_return(b: pd.DataFrame, cal: pd.DatetimeIndex, i: int, hold: int) -> float | None:
    """Open of session i to close of session i+hold-1; a name that stops trading
    mid-hold exits at its last close."""
    d0, d1 = cal[i], cal[min(i + hold - 1, len(cal) - 1)]
    if d0 not in b.index or not np.isfinite(b.at[d0, "open"]) or b.at[d0, "open"] <= 0:
        return None
    seg = b.loc[d0:d1, "close"].dropna()
    return float(seg.iloc[-1] / b.at[d0, "open"] - 1) if len(seg) else None


def snapshots() -> list[tuple[pd.Timestamp, set[str]]]:
    out = []
    for f in sorted(glob.glob(str(DATA / "reference/liquid_universe/*.parquet"))):
        d = pd.read_parquet(f)
        ok = d[(d["passed"]) & (d["price"] > 5) & (d["dollar_volume"] > 10e6)]
        out.append((pd.Timestamp(Path(f).stem), set(ok["symbol"].astype(str))))
    return out


def snapshot_for(snaps, day: pd.Timestamp) -> int | None:
    k = [i for i, (d, _) in enumerate(snaps) if d <= day]
    return k[-1] if k else None


# ------------------------------------------------------------------ evaluation
def attach_returns(ev: pd.DataFrame, cal, spy, snaps, hold: int) -> pd.DataFrame:
    rows = []
    last_entry: dict[str, int] = {}
    for e in ev.sort_values("public").itertuples():
        i = int(cal.searchsorted(e.public, side="right"))  # first session strictly after filing
        if i + hold - 1 >= len(cal) or e.symbol is None:
            continue
        s = snapshot_for(snaps, e.public)
        if s is None or e.public < DEV_START or e.symbol not in snaps[s][1]:
            continue
        if e.issuer in last_entry and i - last_entry[e.issuer] < HOLD:
            continue
        b = bars(e.symbol)
        if b is None:
            continue
        near = b.loc[:e.trans_date, "raw_close"].dropna()
        if not len(near) or abs(e.trans_price / near.iloc[-1] - 1) > 0.25:
            continue
        r, m = window_return(b, cal, i, hold), window_return(spy, cal, i, hold)
        if r is None or m is None:
            continue
        last_entry[e.issuer] = i
        rows.append({**e._asdict(), "entry": cal[i], "i": i, "snap": s, "ret": r, "spy": m, "excess": r - m})
    return pd.DataFrame(rows)


def month_stat(df: pd.DataFrame, cost: float) -> tuple[float, np.ndarray]:
    monthly = (df["excess"] - cost).groupby(df["entry"].dt.to_period("M")).mean()
    return float(monthly.mean()), monthly.to_numpy()


def boot(x: np.ndarray, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    bl = max(1, optimal_block_length(x))
    means = np.array([x[resample_indices(len(x), "stationary", bl, rng)].mean() for _ in range(BOOT)])
    return {"mean_bps": round(x.mean() * 1e4, 2), "ci_bps": [round(np.percentile(means, 2.5) * 1e4, 2),
            round(np.percentile(means, 97.5) * 1e4, 2)], "p_one_sided": float((means <= 0).mean()),
            "months": len(x), "block": bl}


def summarize(df: pd.DataFrame, cost: float) -> dict:
    if df.empty:
        return {"events": 0}
    _, monthly = month_stat(df, cost)
    return {"events": len(df), **boot(monthly), "event_mean_net_bps": round((df["excess"].mean() - cost) * 1e4, 2),
            "hit_rate_vs_spy": round(float((df["excess"] > cost).mean()), 4)}


def placebo(df: pd.DataFrame, cal, spy, snaps, cost: float, observed: float) -> dict:
    """Replace each event's stock with a random name from the same snapshot on
    the same entry date; recompute the same statistic 1000 times."""
    rng = np.random.default_rng(11)
    idxs = np.array(sorted(set(df["i"])))
    names = sorted(set().union(*(snaps[s][1] for s in set(df["snap"]))))
    mat = np.full((len(idxs), len(names)), np.nan, dtype="float32")
    so, sc = spy["open"].to_numpy(), spy["close"].to_numpy()
    mkt = sc[idxs + HOLD - 1] / so[idxs] - 1
    for j, sym in enumerate(names):
        try:
            f = REPO_BARS.read(sym, adjustment="total_return", adjust_ohlc=True)
        except Exception:
            continue
        if f.empty:
            continue
        f = f.assign(date=pd.to_datetime(f["date"])).drop_duplicates("date").set_index("date")
        op = f["open"].reindex(cal).to_numpy()
        cl = f["close"].reindex(cal).ffill(limit=HOLD - 1).to_numpy()
        with np.errstate(all="ignore"):
            mat[:, j] = cl[idxs + HOLD - 1] / op[idxs] - 1 - mkt
    row = {i: k for k, i in enumerate(idxs)}
    col = {n: j for j, n in enumerate(names)}
    pools = {}
    for i, s in {(r.i, r.snap) for r in df.itertuples()}:
        cols = np.array([col[n] for n in snaps[s][1]])
        vals = mat[row[i], cols]
        pools[(i, s)] = vals[np.isfinite(vals) & (np.abs(vals) < 5)]
    keys = [(r.i, r.snap) for r in df.itertuples()]
    months = df["entry"].dt.to_period("M").to_numpy()
    draws = []
    for _ in range(DRAWS):
        ex = np.array([pools[k][rng.integers(len(pools[k]))] for k in keys])
        draws.append(pd.Series(ex - cost).groupby(months).mean().mean())
    draws = np.array(draws, dtype="float64")
    return {"null_mean_bps": round(float(draws.mean()) * 1e4, 2), "null_p95_bps": round(float(np.percentile(draws, 95)) * 1e4, 2),
            "observed_bps": round(float(observed) * 1e4, 2), "p": float((draws >= observed).mean()),
            "pool_median": int(np.median([len(v) for v in pools.values()]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="development years only")
    a = ap.parse_args()
    spy = bars("SPY")
    cal = spy.index
    end = cal[-1] if not a.smoke else DEV_END
    snaps = snapshots()
    trades = load_trades()
    trades["routine"] = routine_flags(trades)
    p = purchases(trades)
    p = p[(p["FILING_DATE"] <= end) & (p["TRANS_DATE"] >= DEV_START - pd.Timedelta(days=45))]
    opp, rout = p[~p["routine"]], p[p["routine"]]
    print(f"purchases {len(p)} (opportunistic {len(opp)}, routine {len(rout)})", flush=True)

    res: dict = {"hypothesis": HYP, "mode": "smoke" if a.smoke else "real", "data_end": str(cal[-1].date())}
    ev = attach_returns(find_events(opp, cal, cluster=True), cal, spy, snaps, HOLD)
    dev, held = ev[ev["entry"] <= DEV_END], ev[ev["entry"] >= HELD_START]
    res["dev"] = {"baseline": summarize(dev, COST), "high_cost": summarize(dev, COST_HIGH)}
    print("dev", json.dumps(res["dev"]), flush=True)
    if a.smoke:  # exercise the placebo mechanics on development data only
        res["dev_placebo"] = placebo(dev, cal, spy, snaps, COST, month_stat(dev, COST)[0])
        print("dev placebo", json.dumps(res["dev_placebo"]), flush=True)
    if not a.smoke:
        res["heldout"] = {"baseline": summarize(held, COST), "high_cost": summarize(held, COST_HIGH)}
        obs = month_stat(held, COST)[0]
        res["placebo"] = placebo(held, cal, spy, snaps, COST, obs)
        h = res["heldout"]["baseline"]
        res["falsifier"] = {
            "ci_excludes_zero_positive": bool(h["ci_bps"][0] > 0),
            "beats_placebo": bool(res["placebo"]["observed_bps"] > res["placebo"]["null_p95_bps"]),
            "sign_agreement": bool(np.sign(h["mean_bps"]) == np.sign(res["dev"]["baseline"]["mean_bps"])),
            "min_100_heldout_events": bool(h["events"] >= 100),
        }
        res["verdict"] = ("SUPPORTED" if all(res["falsifier"].values()) else
                          "INCONCLUSIVE" if h["mean_bps"] > 0 and h["events"] >= 100 else "REJECTED")
        print("heldout", json.dumps(res["heldout"]), json.dumps(res["placebo"]), res["verdict"], flush=True)
    # Descriptive only (not part of the verdict).
    desc = {}
    for hold in (5, 60):
        e2 = attach_returns(find_events(opp, cal, cluster=True), cal, spy, snaps, hold)
        desc[f"clusters_{hold}d"] = _split(e2, a.smoke)
    desc["single_opportunistic_20d"] = _split(attach_returns(find_events(opp, cal, cluster=False), cal, spy, snaps,
                                                             HOLD), a.smoke)
    desc["routine_clusters_20d"] = _split(attach_returns(find_events(rout, cal, cluster=True), cal, spy, snaps,
                                                         HOLD), a.smoke)
    res["descriptive"] = desc
    print("descriptive", json.dumps(desc), flush=True)
    path = OUT / f"result_{res['mode']}.json"
    path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("wrote", path)
    return 0


def _split(df: pd.DataFrame, smoke: bool) -> dict:
    out = {"dev": summarize(df[df["entry"] <= DEV_END], COST) if len(df) else {"events": 0}}
    if not smoke and len(df):
        out["heldout"] = summarize(df[df["entry"] >= HELD_START], COST)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
