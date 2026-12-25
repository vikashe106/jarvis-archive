"""H-a1bcbc043a: late-session index continuation (family F1). Run ONCE.

    python scripts/test_h_a1bcbc043a.py --smoke   # development years only, mechanics
    python scripts/test_h_a1bcbc043a.py           # the one real run (reads held-out)

Implements the registered prediction exactly (hypothesis_registry.jsonl,
registered 2026-09-24T02:37:01Z). Every number below is quoted from it.

Data: Alpaca SIP 1-minute bars (consolidated tape) and SIP NBBO quotes,
verified available on the free key on 2026-09-23. Bars are cached under
C:\\Users\\you\\jarvis\\data\\research\\intraday\\ so the pull happens once.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zoneinfo
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HYP = "H-a1bcbc043a"
ET = zoneinfo.ZoneInfo("America/New_York")
START, END = dt.date(2016, 1, 4), dt.date(2026, 9, 22)
DEV_END, HELD_START = dt.date(2020, 12, 31), dt.date(2021, 1, 4)
PRIMARY = ("SPY", 0.0)
SIGNALS = ["SPY", "QQQ"]
LEVERAGED = {"SSO": "SPY", "SPXL": "SPY", "QLD": "QQQ", "TQQQ": "QQQ"}
THETAS = [0.0, 0.25, 0.5]
BASELINE_BPS = 21.6
FEES_BPS = 0.5
DRAWS = 1000
CACHE = Path(r"C:\Users\you\jarvis\data\research\intraday")
# Minutes used (bar START times, ET): signal, entry, exit, placebo window.
NEEDED = {"09:59", "15:59", "15:30", "15:58", "12:00", "12:28"}


# ------------------------------------------------------------------ data
def _headers() -> dict[str, str]:
    from dotenv import dotenv_values

    v = dotenv_values(r"C:\Users\you\jarvis\.env")
    return {"APCA-API-KEY-ID": v["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": v["ALPACA_API_SECRET"]}


def _get(url: str, h: dict[str, str]) -> dict:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                time.sleep(0.33)  # stay under ~190 requests/minute
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"gave up on {url[:80]}")


def bars(symbol: str) -> pd.DataFrame:
    """The needed minutes of every regular session, from cache or the API."""
    path = CACHE / f"{symbol}_minutes.parquet"
    if path.exists():
        return pd.read_parquet(path)
    h, rows, token = _headers(), [], None
    start = dt.datetime.combine(START, dt.time(13, 0), dt.UTC).isoformat().replace("+00:00", "Z")
    end = dt.datetime.combine(END, dt.time(21, 0), dt.UTC).isoformat().replace("+00:00", "Z")
    pages = 0
    while True:
        q = {"symbols": symbol, "timeframe": "1Min", "start": start, "end": end, "limit": 10000,
             "feed": "sip", "adjustment": "split"}
        if token:
            q["page_token"] = token
        d = _get("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q), h)
        for b in (d.get("bars") or {}).get(symbol, []):
            t = dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET)
            hm = t.strftime("%H:%M")
            if hm in NEEDED:
                rows.append({"date": t.date(), "hm": hm, "o": b["o"], "c": b["c"]})
        token = d.get("next_page_token")
        pages += 1
        if pages % 50 == 0:
            print(f"    {symbol}: {pages} pages", flush=True)
        if not token:
            break
    df = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def spreads(symbol: str, days: list[dt.date]) -> pd.DataFrame:
    """Quoted SIP NBBO spread (bps) at 15:30:00 and 15:58:55 on sampled days."""
    path = CACHE / f"{symbol}_spreads.parquet"
    if path.exists():
        return pd.read_parquet(path)
    try:
        h = _headers()
    except KeyError:
        # Alpaca key unavailable (.env lost it on 2026-09-23). Only the
        # descriptive leveraged funds can reach this; their cost is reported
        # as unavailable rather than guessed. The verdict does not use them.
        return pd.DataFrame(columns=["date", "when", "bps"])
    rows = []
    for d in days:
        for label, hhmmss in (("entry", (15, 30, 0)), ("exit", (15, 58, 55))):
            t0 = dt.datetime(d.year, d.month, d.day, *hhmmss, tzinfo=ET).astimezone(dt.UTC)
            q = {"symbols": symbol, "start": t0.isoformat().replace("+00:00", "Z"),
                 "end": (t0 + dt.timedelta(seconds=5)).isoformat().replace("+00:00", "Z"),
                 "limit": 1, "feed": "sip"}
            try:
                qs = (_get("https://data.alpaca.markets/v2/stocks/quotes?"
                           + urllib.parse.urlencode(q), h).get("quotes") or {}).get(symbol) or []
            except RuntimeError:
                qs = []
            if qs and qs[0]["ap"] > 0 and qs[0]["bp"] > 0:
                mid = (qs[0]["ap"] + qs[0]["bp"]) / 2
                rows.append({"date": d, "when": label, "bps": (qs[0]["ap"] - qs[0]["bp"]) / mid * 1e4})
    df = pd.DataFrame(rows)
    df.to_parquet(path)
    return df


# ------------------------------------------------------------------ build
def daily(symbol: str) -> pd.DataFrame:
    b = bars(symbol)
    p = b.pivot_table(index="date", columns="hm", values=["o", "c"], aggfunc="first")
    out = pd.DataFrame(index=p.index)
    out["close_prev"] = p[("c", "15:59")].shift(1)
    out["at10"] = p[("c", "09:59")]
    out["entry"] = p[("o", "15:30")]
    out["exit"] = p[("c", "15:58")]
    out["pl_entry"] = p[("o", "12:00")]
    out["pl_exit"] = p[("c", "12:28")]
    out = out.dropna(subset=["entry", "exit"])  # early closes have no 15:30 bar
    out["r1"] = out["at10"] / out["close_prev"] - 1
    out["sigma20"] = out["r1"].rolling(20).std().shift(1)
    out["late"] = out["exit"] / out["entry"] - 1
    out["noon"] = out["pl_exit"] / out["pl_entry"] - 1
    out.index = pd.to_datetime(out.index)
    return out.dropna(subset=["r1", "sigma20"])


# ------------------------------------------------------------------ statistics
def boot(x: np.ndarray, seed: int = 7) -> tuple[float, float, float]:
    """Stationary bootstrap over days: (lower95, upper95, one-sided p of mean <= 0)."""
    from jarvis.statistics.bootstrap import optimal_block_length, resample_indices

    x = np.asarray(x, float)
    if len(x) < 8:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bl = max(1, optimal_block_length(x))
    means = np.array([x[resample_indices(len(x), "stationary", bl, rng)].mean() for _ in range(2000)])
    centred = means - means.mean() + 0.0  # null of zero mean
    p = float((centred >= x.mean()).mean())
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), p


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def evaluate(frame: pd.DataFrame, theta: float, cost_bps: float) -> dict:
    sig = frame[frame["r1"] > theta * frame["sigma20"]]
    net = sig["late"].to_numpy() - cost_bps / 1e4
    lo, hi, p = boot(net)
    return {"days": int(len(sig)), "of": int(len(frame)),
            "gross_bps": round(float(sig["late"].mean()) * 1e4, 3),
            "net_bps": round(float(net.mean()) * 1e4, 3) if len(net) else None,
            "ci_bps": [round(lo * 1e4, 3), round(hi * 1e4, 3)], "p_one_sided": round(p, 5),
            "hit_rate": round(float((net > 0).mean()), 4) if len(net) else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="development years only; no held-out output")
    args = ap.parse_args()

    frames = {s: daily(s) for s in SIGNALS + list(LEVERAGED)}
    for s, f in frames.items():
        print(f"{s}: {len(f)} sessions {f.index.min().date()}..{f.index.max().date()}")

    # measured costs: every 10th session of the full sample
    sample_days = [d.date() for d in frames["SPY"].index[::10]]
    cost = {}
    for s in frames:
        sp = spreads(s, sample_days)
        med = sp.groupby("when")["bps"].median() if len(sp) else pd.Series(dtype=float)
        c = float(med.get("entry", np.nan) / 2 + med.get("exit", np.nan) / 2 + FEES_BPS)
        if np.isnan(c) and s in SIGNALS:
            raise SystemExit(f"measured cost for {s} unavailable: the verdict needs it")
        cost[s] = round(c, 3)
    print("measured round-trip cost (bps):", cost)

    def split(f, held):
        return f[f.index >= pd.Timestamp(HELD_START)] if held else f[f.index <= pd.Timestamp(DEV_END)]

    # the leveraged funds take the SIGNAL from their index ETF
    def with_signal(sym):
        f = frames[sym].copy()
        src = frames[LEVERAGED.get(sym, sym)]
        f[["r1", "sigma20"]] = src[["r1", "sigma20"]].reindex(f.index)
        return f.dropna(subset=["r1", "sigma20"])

    if args.smoke:
        dev = {f"{s}|{t}": evaluate(split(frames[s], False), t, cost[s]) for s in SIGNALS for t in THETAS}
        print("SMOKE — development 2016-2020 only (held-out not read):")
        print(json.dumps(dev, indent=1))
        print("unconditional late mean (dev, bps):",
              {s: round(float(split(frames[s], False)["late"].mean()) * 1e4, 3) for s in SIGNALS})
        return 0

    result: dict = {"hypothesis": HYP, "measured_cost_bps": cost, "baseline_cost_bps": BASELINE_BPS}
    for tag, held in (("development", False), ("heldout", True)):
        result[tag] = {f"{s}|theta={t}": {"measured": evaluate(split(frames[s], held), t, cost[s]),
                                           "baseline": evaluate(split(frames[s], held), t, BASELINE_BPS)}
                       for s in SIGNALS for t in THETAS}
    ps = {k: v["measured"]["p_one_sided"] for k, v in result["heldout"].items()}
    result["holm_adjusted"] = holm(ps)

    # placebos, held-out, primary
    held_spy = split(frames["SPY"], True)
    sig_mask = held_spy["r1"] > PRIMARY[1] * held_spy["sigma20"]
    k = int(sig_mask.sum())
    rng = np.random.default_rng(20260924)
    rand = np.array([held_spy["late"].to_numpy()[rng.choice(len(held_spy), k, replace=False)].mean()
                     for _ in range(DRAWS)])
    actual = float(held_spy.loc[sig_mask, "late"].mean())
    result["placebo_random_days"] = {"actual_gross_bps": round(actual * 1e4, 3),
                                     "p95_bps": round(float(np.quantile(rand, 0.95)) * 1e4, 3),
                                     "p_value": round(float((rand >= actual).mean()), 4)}
    diff = (held_spy.loc[sig_mask, "late"] - held_spy.loc[sig_mask, "noon"]).to_numpy()
    lo, hi, _ = boot(diff)
    result["placebo_noon_window"] = {"late_minus_noon_bps": round(float(diff.mean()) * 1e4, 3),
                                     "ci_bps": [round(lo * 1e4, 3), round(hi * 1e4, 3)]}
    result["unconditional_late_bps"] = {s: round(float(split(frames[s], True)["late"].mean()) * 1e4, 3)
                                        for s in SIGNALS}
    result["leveraged_descriptive_heldout"] = {
        s: {"measured": evaluate(split(with_signal(s), True), 0.0, cost[s]),
            "baseline": evaluate(split(with_signal(s), True), 0.0, BASELINE_BPS)} for s in LEVERAGED}

    prim = result["heldout"]["SPY|theta=0.0"]["measured"]
    dev_prim = result["development"]["SPY|theta=0.0"]["measured"]
    checks = {
        "primary_ci_excludes_zero": prim["ci_bps"][0] > 0,
        "primary_survives_holm": result["holm_adjusted"]["SPY|theta=0.0"] < 0.05,
        "any_variant_survives_holm": any(v < 0.05 for v in result["holm_adjusted"].values()),
        "beats_random_day_placebo": actual > np.quantile(rand, 0.95),
        "beats_noon_window_placebo": lo > 0,
        "dev_heldout_sign_agree": np.sign(prim["net_bps"] or 0) == np.sign(dev_prim["net_bps"] or 0),
    }
    result["checks"] = {k2: bool(v) for k2, v in checks.items()}
    supported = checks["primary_ci_excludes_zero"] and checks["primary_survives_holm"] and all(
        checks[c] for c in ("beats_random_day_placebo", "beats_noon_window_placebo", "dev_heldout_sign_agree"))
    # Verdict reading fixed BEFORE the run (see commit message): SUPPORTED needs
    # every check; a positive primary whose CI spans 0 is INCONCLUSIVE (paper
    # only, not evidence); everything else -- including a positive, significant
    # result that fails a placebo -- is REJECTED.
    ci_spans_zero = prim["ci_bps"][0] <= 0 <= prim["ci_bps"][1]
    result["verdict"] = ("SUPPORTED" if supported else
                         "INCONCLUSIVE" if (prim["net_bps"] or 0) > 0 and ci_spans_zero else "REJECTED")
    result["run_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    out = Path(r"C:\Users\you\jarvis\data\research\h_a1bcbc043a.json")
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
