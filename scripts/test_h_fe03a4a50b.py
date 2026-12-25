"""H-fe03a4a50b: stocks-in-play opening-range breakout, long-only (family F2). Run ONCE.

    python scripts/test_h_fe03a4a50b.py --smoke   # development days only, mechanics
    python scripts/test_h_fe03a4a50b.py           # the one real run (reads held-out)

Implements the registered prediction (hypothesis_registry.jsonl, trial #25).
Interpretation fixed before any outcome was read: ARM A ranks the day's names
by RVOL5, takes the top 20, then keeps those with RVOL5 >= 2 and C > O (the
only reading computable exactly from the top-40 full-session superset).
Inputs: data\\research\\sip\\ (pull_stocks_in_play.py + _extras.py).
"""

from __future__ import annotations

import argparse
import datetime as dt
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

HYP = "H-fe03a4a50b"
SIP = Path(r"C:\Users\you\jarvis\data\research\sip")
INTRADAY = Path(r"C:\Users\you\jarvis\data\research\intraday")
DEV_END, HELD_START = dt.date(2020, 12, 31), dt.date(2021, 1, 4)
TOP, TOP5, MIN_RVOL = 20, 5, 2.0
COST, COST_LOW = 21.6e-4, 10e-4
BOOT = 5000
RANGE = ["09:30", "09:31", "09:32", "09:33", "09:34"]


# ------------------------------------------------------------------ mechanics
def minutes(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    return df.assign(hm=t.dt.strftime("%H:%M")).sort_values(["symbol", "hm"])


def opening_range(g: pd.DataFrame) -> dict | None:
    r = g[g["hm"].isin(RANGE)]
    if r.empty or r["hm"].iloc[0] != "09:30":
        return None
    return {"H": float(r["h"].max()), "L": float(r["l"].min()), "O": float(r["o"].iloc[0]),
            "C": float(r["c"].iloc[-1])}


def simulate(g: pd.DataFrame, rng_: dict) -> dict | None:
    """One trade under the registered entry/exit rules; None if never filled."""
    stop = round(rng_["H"] + 0.01, 4)
    limit = stop * 1.001
    bars = g[g["hm"] >= "09:35"].reset_index(drop=True)
    entry, k0 = None, None
    triggered = False
    for k, b in bars.iterrows():
        if b["hm"] >= "10:30":
            break
        if not triggered and b["h"] >= stop:
            triggered = True
            if b["l"] <= limit:
                entry, k0 = min(limit, max(b["o"], stop)), k
                break
            continue
        if triggered and b["l"] <= limit:
            entry, k0 = min(b["o"], limit), k
            break
    if entry is None:
        return None
    L = rng_["L"]
    fill_bar = bars.iloc[k0]
    if fill_bar["l"] <= L:
        return {"entry": entry, "exit": L, "how": "stop_fill_bar"}
    exit_px, how = None, "close"
    for _, b in bars.iloc[k0 + 1:].iterrows():
        if b["hm"] > "15:54":
            break
        if b["l"] <= L:
            exit_px, how = min(b["o"], L), "stop"
            break
        exit_px = b["c"]
    if exit_px is None:
        exit_px = fill_bar["c"]
    return {"entry": entry, "exit": exit_px, "how": how}


def trades_for(df: pd.DataFrame, names: list[str]) -> list[dict]:
    out = []
    for sym in names:
        g = df[df["symbol"] == sym]
        r = opening_range(g)
        if r is None:
            continue
        t = simulate(g, r)
        if t is not None:
            out.append({"symbol": sym, "gross": t["exit"] / t["entry"] - 1, "how": t["how"]})
    return out


# ------------------------------------------------------------------ one day
def day_result(day: dt.date) -> dict | None:
    full_path = SIP / f"{day}.parquet"
    full = minutes(pd.read_parquet(full_path))
    if full.empty or full["hm"].max() < "15:50":  # early close
        return None
    ranked = full.groupby("symbol")["rvol5"].first().sort_values(ascending=False)
    top = ranked.head(TOP)
    cands = []
    for sym, rv in top.items():
        r = opening_range(full[full["symbol"] == sym])
        if r and rv >= MIN_RVOL and r["C"] > r["O"]:
            cands.append(sym)
    news_path = SIP / "news" / f"{day}.json"
    with_news = set()
    if news_path.exists():
        for n in json.loads(news_path.read_text(encoding="utf-8")):
            with_news.update(n.get("symbols", []))
    a = trades_for(full, cands)
    c = [t for t in a if t["symbol"] in with_news]
    no_news = [t for t in a if t["symbol"] not in with_news]
    top5 = [t for t in a if t["symbol"] in set(cands[:TOP5])]
    plac_path = SIP / f"{day}_placebo.parquet"
    placebo = []
    if plac_path.exists():
        p = pd.read_parquet(plac_path)
        if not p.empty:
            p = minutes(p)
            placebo = trades_for(p, sorted(p["symbol"].unique()))
    return {"day": day, "cands": len(cands), "A": a, "C": c, "A_no_news": no_news, "top5": top5,
            "placebo": placebo, "news_file": news_path.exists(), "placebo_file": plac_path.exists()}


# ------------------------------------------------------------------ statistics
def boot(x: np.ndarray, seed: int = 3) -> dict:
    if len(x) < 10:
        return {"days": len(x)}
    rng = np.random.default_rng(seed)
    bl = max(1, optimal_block_length(x))
    means = np.array([x[resample_indices(len(x), "stationary", bl, rng)].mean() for _ in range(BOOT)])
    return {"mean_bps": round(float(x.mean()) * 1e4, 3),
            "ci_bps": [round(float(np.percentile(means, 2.5)) * 1e4, 3),
                       round(float(np.percentile(means, 97.5)) * 1e4, 3)],
            "p_one_sided": float((means <= 0).mean()), "days": len(x), "block": bl}


def day_series(results: list[dict], arm: str, cost: float) -> pd.Series:
    return pd.Series({r["day"]: np.mean([t["gross"] for t in r[arm]]) - cost for r in results if r[arm]},
                     dtype=float)


def arm_summary(results: list[dict], arm: str) -> dict:
    net = day_series(results, arm, COST)
    trades = [t for r in results for t in r[arm]]
    out = {"net_21_6": boot(net.to_numpy()), "net_10": boot(day_series(results, arm, COST_LOW).to_numpy()),
           "break_even_cost_bps": round(float(day_series(results, arm, 0.0).mean()) * 1e4, 3) if len(net) else None,
           "trades": len(trades), "days_with_trade": len(net), "days": len(results)}
    if len(net):
        by_year = net.groupby([d.year for d in net.index]).sum()
        out["by_year_sum_net_bps"] = {int(y): round(float(v) * 1e4, 1) for y, v in by_year.items()}
        out["exit_mix"] = pd.Series([t["how"] for t in trades]).value_counts().to_dict()
    return out


def placebo_diff(results: list[dict], arm: str) -> dict:
    a, p = day_series(results, arm, COST), day_series(results, "placebo", COST)
    both = a.index.intersection(p.index)
    return boot((a[both] - p[both]).to_numpy())


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    out, order = {}, sorted(ps, key=ps.get)
    for k, name in enumerate(order):
        if ps[name] <= alpha / (len(order) - k):
            out[name] = True
        else:
            out.update({n: False for n in order[k:]})
            break
    return out


def spy_same_session(days: list[dt.date]) -> dict:
    """Descriptive proxy: SPY 09:59 close -> 15:58 close (the minutes cached for E1)."""
    m = pd.read_parquet(INTRADAY / "SPY_minutes.parquet")
    m = m[m["hm"].isin(["09:59", "15:58"])].pivot_table(index="date", columns="hm", values="c")
    r = (m["15:58"] / m["09:59"] - 1).dropna()
    r = r[[pd.Timestamp(d).date() in set(days) for d in r.index]]
    return boot(r.to_numpy())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    days = sorted(dt.date.fromisoformat(p.stem) for p in SIP.glob("????-??-??.parquet"))
    if a.smoke:
        days = [d for d in days if d <= DEV_END]
    results = []
    for n, d in enumerate(days):
        r = day_result(d)
        if r is not None:
            results.append(r)
        if n % 250 == 0:
            print(f"{d} {n}/{len(days)}", flush=True)
    dev = [r for r in results if r["day"] <= DEV_END]
    held = [r for r in results if r["day"] >= HELD_START]
    arms = ["A", "C", "A_no_news", "top5", "placebo"]
    res: dict = {"hypothesis": HYP, "mode": "smoke" if a.smoke else "real",
                 "coverage": {"news_files": sum(r["news_file"] for r in results),
                              "placebo_files": sum(r["placebo_file"] for r in results), "days": len(results)}}
    res["dev"] = {arm: arm_summary(dev, arm) for arm in arms}
    res["dev"]["placebo_diff"] = {arm: placebo_diff(dev, arm) for arm in ("A", "C")}
    res["dev"]["spy_proxy"] = spy_same_session([r["day"] for r in dev])
    if not a.smoke:
        res["heldout"] = {arm: arm_summary(held, arm) for arm in arms}
        res["heldout"]["placebo_diff"] = {arm: placebo_diff(held, arm) for arm in ("A", "C")}
        res["heldout"]["spy_proxy"] = spy_same_session([r["day"] for r in held])
        h = res["heldout"]
        ps = {arm: h[arm]["net_21_6"].get("p_one_sided", 1.0) for arm in ("A", "C")}
        survive = [arm for arm, ok in holm(ps).items() if ok]
        beats = {arm: bool(h["placebo_diff"][arm].get("ci_bps", [0])[0] > 0) for arm in survive}
        years = h["A"].get("by_year_sum_net_bps", {})
        total = sum(years.values())
        top_share = max(years.values()) / total if total > 0 and years else None
        prim = h["A"]["net_21_6"].get("mean_bps", 0.0)
        res["falsifier"] = {
            "holm_survivors": survive,
            "survivors_beat_placebo": beats,
            "primary_ci_excludes_zero": bool(h["A"]["net_21_6"].get("ci_bps", [0])[0] > 0),
            "sign_agreement": bool(np.sign(prim) == np.sign(res["dev"]["A"]["net_21_6"].get("mean_bps", 0.0))),
            "max_year_share_of_heldout_pnl": None if top_share is None else round(top_share, 3),
        }
        fz = res["falsifier"]
        ok = ("A" in survive and all(beats.values()) and fz["sign_agreement"]
              and top_share is not None and top_share <= 0.5)
        res["verdict"] = "SUPPORTED" if ok else "REJECTED"
    out = SIP / f"result_{res['mode']}.json"
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
