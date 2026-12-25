"""Follow-up E2 pull (H-fe03a4a50b): news for each day's top-40 names and bars
for a matched random placebo. Data only: no outcome is read.

    python scripts/pull_stocks_in_play_extras.py     # resumable; waits for the main pull

Starts once data\\research\\sip\\pull.log ends with "done" (shares Alpaca's rate
limit with the main pull). For every day with a full-session file:
  1. Alpaca/Benzinga news with created_at 04:00-09:30 ET for the day's top-40
     symbols -> news\\YYYY-MM-DD.json
  2. 20 placebo names drawn with a fixed per-day seed from that day's
     first-5-minute names whose 09:34 close > 09:30 open (any RVOL; drawn from
     first-5-minute data only), full-session bars -> YYYY-MM-DD_placebo.parquet
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pull_stocks_in_play as main_pull

OUT = main_pull.OUT
ET = main_pull.ET
PLACEBO_N = 20
SEED = 20260924


def log(msg: str) -> None:
    main_pull.log(f"[extras] {msg}")


def main_done() -> bool:
    try:
        lines = (OUT / "pull.log").read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return False
    return any(line.endswith("  done") for line in lines[-3:])


def news(symbols: list[str], day: dt.date, h) -> list[dict]:
    t0 = dt.datetime(day.year, day.month, day.day, 4, 0, tzinfo=ET)
    t1 = dt.datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
    rows, token = [], None
    while True:
        q = {"symbols": ",".join(symbols), "limit": 50, "include_content": "false", "sort": "asc",
             "start": t0.astimezone(dt.UTC).isoformat().replace("+00:00", "Z"),
             "end": t1.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")}
        if token:
            q["page_token"] = token
        d = main_pull.get("https://data.alpaca.markets/v1beta1/news?" + urllib.parse.urlencode(q), h)
        rows += [{"id": n["id"], "created_at": n["created_at"], "symbols": n.get("symbols", []),
                  "headline": n.get("headline", ""), "source": n.get("source")} for n in d.get("news", [])]
        token = d.get("next_page_token")
        if not token:
            return rows


def placebo_names(day: dt.date) -> list[str]:
    first = pd.read_parquet(OUT / f"{day}_open.parquet")
    if first.empty:
        return []
    first = first.sort_values(["symbol", "t"])
    g = first.groupby("symbol")
    up = sorted(s for s, o, c in zip(g["o"].first().index, g["o"].first(), g["c"].last(), strict=True) if c > o)
    rng = np.random.default_rng(SEED + day.toordinal())
    return sorted(rng.choice(up, size=min(PLACEBO_N, len(up)), replace=False).tolist()) if up else []


def main() -> int:
    while not main_done():
        time.sleep(600)
    log("start")
    h = main_pull.headers()
    (OUT / "news").mkdir(exist_ok=True)
    days = sorted(dt.date.fromisoformat(p.stem) for p in OUT.glob("????-??-??.parquet"))
    for n, day in enumerate(days):
        npath, ppath = OUT / "news" / f"{day}.json", OUT / f"{day}_placebo.parquet"
        if not npath.exists():
            syms = sorted(pd.read_parquet(OUT / f"{day}.parquet")["symbol"].unique())
            npath.write_text(json.dumps(news(syms, day, h)), encoding="utf-8")
        if not ppath.exists():
            names = placebo_names(day)
            o0 = dt.datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
            rows = main_pull.bars(names, o0, o0.replace(hour=16, minute=0), h) if names else []
            pd.DataFrame(rows).to_parquet(ppath)
        if n % 50 == 0:
            log(f"{day}: {n + 1}/{len(days)}")
    log("done")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise
