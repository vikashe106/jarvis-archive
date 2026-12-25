"""How much does an equal-weight long-only book give away to SPY, and why?

Three independent families now fail the same way. Fundamentals rank the universe
at +0.75%/month and lose to SPY at -0.04%. PEAD is t=2.75 against its cohort and
t=1.66 against SPY. The earnings premium is +44bps within a name and -5.1bps net
against SPY. In each case the ranking works and the benchmark comparison does
not, and the ledger already named the reason: only 44.4% of that universe beat
SPY over a month, so the book starts several points behind before any signal
fires.

That is a property of the *universe and the weighting*, not of any signal, and it
has never been measured directly. This measures it, with no signal involved at
all, so there is nothing here to overfit.

Three questions:

**How lopsided is the cross-section?** If the median name loses to the index,
picking names at random loses, and a signal has to pay for that before it earns
anything.

**Does the handicap shrink in large caps?** SPY is cap-weighted, so its return is
dominated by its biggest members. An equal-weight book of mega-caps holds roughly
what the index holds; an equal-weight book of the whole market does not.

**Does cap-weighting fix it?** If the handicap is purely a weighting artefact,
weighting the book the way the index weights itself should close it.

Dollar volume stands in for market cap, and the first version of this got that
badly wrong. Leveraged and inverse ETFs turn over enormous dollar amounts
against tiny assets, so "the 50 largest by dollar volume" came back as a
portfolio of TQQQ, SQQQ and SOXL -- which decay -- and reported the largest
names as the *worst* performers at -5.23% per hold. Funds are now excluded and
only SEC-filing operating companies are ranked. Dollar volume still tilts
toward high-turnover names and is not market cap, which is why no market-cap
claim is made from it; the ranking is used only to separate large from small.

Current market cap is deliberately not fetched to fix this. A company that is
mega-cap today was not one in 2016, and sorting a ten-year panel by today's size
is look-ahead of exactly the kind this project spends its time removing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.paths import data_root
from jarvis.statistics.significance import mean_significance
from jarvis.storage.bars import total_return_adjust

# The configured data root, so the study runs from a worktree too.
PANEL = data_root() / "panels/swing_panel_10y.parquet"
BARS = data_root() / "historical/daily"
HORIZON = "fwd_ret_20d"
HOLD = 20


def forward_returns(ticker: str) -> pd.Series:
    frame = pd.read_parquet(BARS / f"{ticker}.parquet").sort_values("date")
    adj = total_return_adjust(frame)
    factor = frame["close"].astype("float64") / adj
    opens = (frame["open"].astype("float64") / factor).to_numpy()
    index = pd.to_datetime(frame["date"]).to_numpy()
    # Open of t+1 to open of t+1+HOLD, matching the panel's entry convention.
    out = np.full(len(opens), np.nan)
    for i in range(len(opens) - HOLD - 1):
        a = opens[i + 1]
        if a > 0:
            out[i] = opens[i + 1 + HOLD] / a - 1.0
    return pd.Series(out, index=pd.to_datetime(index)).dropna()


def spy_forward() -> pd.Series:
    return forward_returns("SPY")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-per-day", type=int, default=200)
    ap.add_argument("--panel", default=str(PANEL),
                    help="panel parquet; a bare name is read from the data root's panels/")
    ap.add_argument("--until", default=None,
                    help="last date to include (YYYY-MM-DD), to compare panels on common dates")
    args = ap.parse_args()
    panel = Path(args.panel)
    if not panel.is_absolute() and not panel.exists():
        panel = data_root() / "panels" / panel
    print(f"panel: {panel}")

    frame = pd.read_parquet(
        panel, columns=["symbol", "date", HORIZON, "dollar_volume"]
    ).dropna(subset=[HORIZON, "dollar_volume"])
    frame[HORIZON] = frame[HORIZON].astype("float32")
    if args.until:
        frame = frame[pd.to_datetime(frame["date"]) <= pd.Timestamp(args.until)]
    counts = frame.groupby("date")["symbol"].transform("size")
    frame = frame[counts >= args.min_per_day].copy()

    # Operating companies only. Funds are the contamination: they are ranked by
    # turnover rather than size and the leveraged ones dominate the top.
    from jarvis.providers.broker.sectors import sector_store
    from jarvis.providers.etf_sectors import fund_sector

    store = sector_store()
    symbols = frame["symbol"].unique()
    operating = {
        s for s in symbols if fund_sector(s) is None and store.get(s) is not None
    }
    print(f"operating companies: {len(operating):,} of {len(symbols):,} symbols")
    frame = frame[frame["symbol"].isin(operating)].copy()

    bench = spy_forward()
    bench.index = pd.to_datetime(bench.index)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["spy"] = frame["date"].map(bench)
    frame = frame.dropna(subset=["spy"])
    print(
        f"{len(frame):,} symbol-days, {frame['symbol'].nunique():,} symbols, "
        f"{frame['date'].nunique():,} dates, {HOLD}-session holds"
    )

    # -- 1. how lopsided is the cross-section ------------------------------
    frame["beats"] = frame[HORIZON] > frame["spy"]
    daily_share = frame.groupby("date")["beats"].mean()
    print("\n1. SHARE OF NAMES THAT BEAT SPY OVER THE HOLD")
    print(f"   mean {daily_share.mean():.1%}   median {daily_share.median():.1%}")
    print(
        "   A coin would be 50%. Anything below means picking at random loses,"
        "\n   and a signal must pay that back before it earns anything."
    )

    # -- 2. does it shrink in large caps ------------------------------------
    frame["size_rank"] = frame.groupby("date")["dollar_volume"].rank(
        pct=True, ascending=False, method="first"
    )
    print("\n2. EQUAL-WEIGHT BOOK OF THE LARGEST N NAMES, EXCESS OVER SPY")
    print(f"   {'universe':>18} {'excess/hold':>12} {'t':>7} {'beats SPY':>10}")
    for label, mask in (
        ("top 50", frame["size_rank"] <= 50 / frame.groupby("date")["symbol"].transform("size")),
        ("top 10%", frame["size_rank"] <= 0.10),
        ("top 25%", frame["size_rank"] <= 0.25),
        ("top 50%", frame["size_rank"] <= 0.50),
        ("everything", frame["size_rank"] <= 1.01),
        ("bottom 50%", frame["size_rank"] > 0.50),
    ):
        sub = frame[mask]
        if sub.empty:
            continue
        daily = sub.groupby("date").apply(
            lambda g: g[HORIZON].mean() - g["spy"].iloc[0], include_groups=False
        ).dropna()
        if len(daily) < 60:
            continue
        result = mean_significance(daily.to_numpy(), holding_periods=HOLD)
        share = sub.groupby("date")["beats"].mean().mean()
        print(
            f"   {label:>18} {daily.mean() * 100:>11.2f}% {result.t_statistic:>7.2f}"
            f" {share:>9.1%}"
        )

    # -- 2b. the same question asked with real indices ----------------------
    #
    # Dollar volume is not market cap, and section 2 above shows it failing as a
    # proxy: the "largest" names by turnover are the high-beta ones. RSP holds
    # exactly the S&P 500 that SPY holds and differs only in weighting, so the
    # difference between them isolates the weighting effect with no proxy at all.
    print("\n2b. WEIGHTING ISOLATED, USING REAL INDICES (excess over SPY)")
    for ticker, note in (
        ("RSP", "same 500 names, equal weight -- pure weighting effect"),
        ("IWM", "small caps"),
        ("QQQ", "mega-cap concentration"),
    ):
        path = BARS / f"{ticker}.parquet"
        if not path.exists():
            continue
        other = forward_returns(ticker)
        joined = pd.concat({"x": other, "spy": bench}, axis=1).dropna()
        diff = (joined["x"] - joined["spy"]).to_numpy()
        res = mean_significance(diff, holding_periods=HOLD)
        annual = (1 + diff.mean()) ** 12.6 - 1
        print(
            f"   {ticker}  {diff.mean() * 100:>7.2f}% per hold  "
            f"t={res.t_statistic:>6.2f}  ~{annual * 100:>6.1f}%/yr   {note}"
        )

    # -- 3. does cap-weighting fix it ---------------------------------------
    print("\n3. WEIGHTING, WHOLE UNIVERSE, EXCESS OVER SPY")
    for label, weighter in (
        ("equal weight", None),
        ("dollar-volume weight", "dollar_volume"),
        ("sqrt dollar-volume", "sqrt"),
    ):
        def excess(group: pd.DataFrame, how=weighter) -> float:
            if how is None:
                port = group[HORIZON].mean()
            else:
                w = group["dollar_volume"].to_numpy(dtype="float64")
                if how == "sqrt":
                    w = np.sqrt(w)
                total = w.sum()
                if total <= 0:
                    return np.nan
                port = float((group[HORIZON].to_numpy() * w).sum() / total)
            return port - float(group["spy"].iloc[0])

        daily = frame.groupby("date").apply(excess, include_groups=False).dropna()
        result = mean_significance(daily.to_numpy(), holding_periods=HOLD)
        print(
            f"   {label:>22} {daily.mean() * 100:>8.2f}%  t={result.t_statistic:>6.2f}"
            f"  p={result.p_value:.4f}"
        )

    print(
        "\nIf the handicap disappears in large caps or under cap weighting, every"
        "\nfamily rejected against SPY was rejected under the wrong construction"
        "\nand deserves a re-test. If it does not, an equal-weight long-only book"
        "\ncannot beat this index and the honest answer is to hold the index."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
