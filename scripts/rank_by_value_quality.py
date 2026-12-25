"""Rank the liquid universe on value and quality, as of the last close.

The operator asked for the ten best equities to *hold*, on expected value,
valuation and beta. This builds that list from point-in-time SEC filings rather
than from price history, and it is a different question from everything the
trend work asked.

What is deliberately NOT here: the trend composite. It measured -4.3bps per
five days on the ten-year panel, t=-0.65, every feature individually negative.
Ranking on "has already gone up" is the thing this project has most thoroughly
established does not work, so it appears below only as a reported column.

**The prior on this screen.** Point-in-time fundamentals were tested here as a
monthly-rebalanced long/short and rejected: net excess -0.04%/month, p=0.90, on
a 162-name sample. That result is a real prior and it is why nothing here is
called an edge. Two things differ now and neither rescues it into a return
claim: coverage is several times wider, and the intended use is buy-and-hold,
which removes the turnover cost that dominated the rejected version.

So this is a *screen*, not a signal. It answers "which of these businesses are
profitable, solvent and not expensive", which is a statement about the companies
and is true or false on the filings. It does not answer "which will outperform",
and the distinction is the whole point.

**Why the two legs are equal-weighted and not optimised.** There is no evidence
here justifying any other weighting, and fitting weights on one cross-section
would be curve-fitting a number with no out-of-sample meaning. An equal weight
is the honest default when you have no information about the ratio.

**Traps guarded explicitly.** A pure cheapness sort fills its top with
distressed companies -- a stock that has halved is twice as "cheap" on every
ratio. Requiring positive earnings *and* positive operating cash flow removes
the ones whose cheapness is a market judgement about survival rather than a
bargain. It does not remove all of them.

**Non-USD filers are excluded, and this is not fussiness.** The first run of
this screen put ASX, TCOM, BABA, JD and PDD in its top six on earnings yields
of 20-125%. None was real. Foreign private issuers file in their own currency
-- CNY for the Chinese names, TWD for ASX -- and `parse_company_facts` pools
every unit into one fact list, so a CNY net income gets divided by a USD market
cap and the yield comes out inflated by the exchange rate. TCOM's "124.9%"
earnings yield is a 7.1x currency error. ASX compounds it: the share count is
ordinary shares while the price is per ADS worth two of them, overstating market
cap 5.6x.

Both are fixable in principle and neither is fixed here: the currency needs a
point-in-time FX series to be honest about, and the ADS ratio is not in the
filings at all. So the screen requires the company's own core financials to be
denominated in USD, which is a statement about what can be computed correctly
rather than a view about foreign companies.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from jarvis.research.fundamental_features import compute_features
from jarvis.research.fundamental_universe import FilerClass, UniverseScreen, classify
from jarvis.research.share_basis import split_events_from_frame
from jarvis.research.fundamentals import (
    FundamentalsRepository,
    TickerMap,
    reporting_currency,
)
from jarvis.risk.beta import beta_store
from jarvis.risk.clusters import cluster_store
from jarvis.risk.manager import RiskManager
from jarvis.storage.bars import total_return_adjust

REPO = Path(__file__).resolve().parents[1]
BARS = REPO / "data/historical/daily"

# Cheapness. Every one is a fundamental over market value, so a higher number
# is a cheaper company on that measure.
VALUE = ("earnings_yield", "operating_cash_flow_yield", "book_to_market", "sales_yield")
# Business quality. accruals and debt_to_equity are inverted at scoring time.
QUALITY = (
    "return_on_equity",
    "return_on_assets",
    "operating_margin",
    "accruals",
    "debt_to_equity",
)
INVERTED = {"accruals", "debt_to_equity"}
GROWTH = ("revenue_growth", "earnings_growth")


# Monetary concepts whose denomination decides whether a yield is computable.
_MONETARY = (
    "revenue",
    "net_income",
    "operating_income",
    "operating_cash_flow",
    "assets",
    "equity",
)


def winsorized_z(s: pd.Series, lo: float = 0.02, hi: float = 0.98) -> pd.Series:
    """Z-score after clipping tails.

    Fundamental ratios have unbounded tails -- a company with near-zero equity
    reports a book-to-market in the thousands -- and a single such name would
    otherwise dominate the mean and standard deviation of the whole column.
    """
    clipped = s.clip(s.quantile(lo), s.quantile(hi))
    sd = clipped.std()
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return (clipped - clipped.mean()) / sd


def price_facts(symbol: str, as_of: dt.date, sessions: int = 252) -> dict | None:
    """Last close, trailing return, 200d distance and beta inputs, from bars."""
    path = BARS / f"{symbol}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path).sort_values("date")
    df = df[pd.to_datetime(df["date"]).dt.date <= as_of]
    if len(df) < 210:
        return None
    adj = total_return_adjust(df)
    adj.index = pd.to_datetime(df["date"]).to_numpy()
    close = float(df["close"].iloc[-1])
    splits = split_events_from_frame(df)
    sma200 = float(adj.rolling(200).mean().iloc[-1])
    rets = adj.pct_change().dropna().iloc[-sessions:]
    return {
        "close": close,
        "splits": splits,
        "last_bar": pd.to_datetime(df["date"].iloc[-1]).date(),
        "above_200d": float(adj.iloc[-1] / sma200 - 1.0) if sma200 > 0 else np.nan,
        "ret_12m": float(adj.iloc[-1] / adj.iloc[-min(len(adj), 252)] - 1.0),
        "returns": rets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", default="data/reference/investable_candidates.csv")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-dollar-volume", type=float, default=50e6)
    ap.add_argument("--out", default="data/research/value_quality_ranking.csv")
    args = ap.parse_args()

    mapping = TickerMap.from_payload(
        json.loads((REPO / "data/reference/sec_tickers.json").read_text(encoding="utf-8"))
    )
    repo = FundamentalsRepository(REPO / "data/fundamentals")
    screen = UniverseScreen()

    cand = pd.read_csv(args.candidates).head(args.limit)
    cand = cand[cand["dollar_volume"] >= args.min_dollar_volume]

    # Benchmark returns for beta, from the same bars on the same calendar.
    spy = price_facts("SPY", dt.date.today())
    if spy is None:
        print("SPY bars missing")
        return 1
    as_of = spy["last_bar"]
    print(f"as of {as_of} (last completed session); SPY close {spy['close']:.2f}")

    betas = beta_store()
    clusters = cluster_store()
    rows: list[dict] = []
    rejected: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for sym in (str(s).strip().upper() for s in cand["symbol"]):
        cik = mapping.cik(sym)
        if cik is None:
            reject("no CIK")
            continue
        company = repo.read(cik) if repo.has(cik) else None
        if company is None:
            reject("no filings cached")
            continue
        verdict, _ = classify(company, as_of, screen)
        if verdict is not FilerClass.OPERATING:
            reject(verdict.name)
            continue
        currency = reporting_currency(company)
        if currency != "USD":
            reject(f"reports in {currency}, not USD")
            continue
        pf = price_facts(sym, as_of)
        if pf is None or pf["last_bar"] != as_of:
            reject("stale or short bars")
            continue
        feats = compute_features(company, as_of, price=pf["close"], split_events=pf["splits"])
        d = {f: getattr(feats, f, None) for f in (*VALUE, *QUALITY, *GROWTH)}
        if d["earnings_yield"] is None or d["operating_cash_flow_yield"] is None:
            reject("no valuation (shares outstanding missing)")
            continue
        # The value-trap guard, stated in the docstring.
        if d["earnings_yield"] <= 0 or d["operating_cash_flow_yield"] <= 0:
            reject("unprofitable or negative operating cash flow")
            continue

        # Operating profitability. Net income includes items that are not
        # earnings power: LYFT ranked 2nd on the first clean run with a 44.9%
        # earnings yield and 94.1% ROE, on $2.84bn of net income against $1.17bn
        # of operating cash flow and an operating loss of $190m. That is a
        # deferred-tax valuation-allowance release -- a real, audited, one-time
        # non-cash gain, and worth nothing to a holder next year. Requiring the
        # operating line to be positive is what separates a company that earns
        # money from one that reported some.
        if d["operating_margin"] is None or d["operating_margin"] <= 0:
            reject("operating loss (earnings are non-operating)")
            continue

        # Completeness. A mean over whichever components happen to exist scores
        # a name on fewer dimensions than its peers and calls the result
        # comparable. VRSN topped the quality leg of the first run on three of
        # five components: its ROE and debt-to-equity are undefined because
        # stockholders' equity is negative after years of buybacks, so the two
        # absent dimensions are absent for an adverse reason and dropping them
        # flattered the name. Missing is not neutral.
        if any(d[c] is None for c in VALUE):
            reject("incomplete value components")
            continue
        if sum(d[c] is None for c in QUALITY) > 1:
            reject("incomplete quality components (>1 of 5 missing)")
            continue

        # Beta comes from the project's own store, not a fresh OLS fit here.
        # A raw 252-day regression is dominated by idiosyncratic events -- EIX
        # took a single -23% day on 2026-08-31 and regresses to beta 0.04 with
        # an R-squared of 0.001, which is not a low-beta stock, it is an
        # unidentifiable one. BetaStore shrinks toward 1.0 and exposes
        # `is_weakly_identified` so the difference stays visible.
        est = betas.get(sym)
        beta = float(est.beta) if est else float("nan")
        beta_raw = float(est.beta_raw) if est else float("nan")
        r2 = float(est.r2) if est else float("nan")
        weak = bool(est.is_weakly_identified) if est else True

        rows.append(
            {
                "symbol": sym,
                "close": pf["close"],
                **{k: (float(v) if v is not None else np.nan) for k, v in d.items()},
                "beta": beta,
                "beta_raw": beta_raw,
                "beta_r2": r2,
                "beta_weak": weak,
                "currency": currency,
                "ret_12m": pf["ret_12m"],
                "above_200d": pf["above_200d"],
                "sector": RiskManager.sector_of(sym),
                "cluster": clusters.get(sym),
                "dollar_volume": float(
                    cand.loc[cand["symbol"].str.upper() == sym, "dollar_volume"].iloc[0]
                ),
            }
        )

    frame = pd.DataFrame(rows)
    print(f"\nscored {len(frame):,} operating companies")
    print("excluded:")
    for reason, n in sorted(rejected.items(), key=lambda kv: -kv[1]):
        print(f"  {n:>5}  {reason}")
    if frame.empty:
        return 1

    for col in (*VALUE, *QUALITY, *GROWTH):
        z = winsorized_z(frame[col].astype(float))
        frame[f"z_{col}"] = -z if col in INVERTED else z
    frame["value_z"] = frame[[f"z_{c}" for c in VALUE]].mean(axis=1)
    frame["quality_z"] = frame[[f"z_{c}" for c in QUALITY]].mean(axis=1)
    frame["growth_z"] = frame[[f"z_{c}" for c in GROWTH]].mean(axis=1)
    frame["score"] = frame[["value_z", "quality_z"]].mean(axis=1)
    frame = frame.sort_values("score", ascending=False).reset_index(drop=True)
    frame["rank"] = frame.index + 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)

    top = frame.head(args.top)
    print("\n" + "=" * 98)
    print(f"TOP {args.top} ON VALUE + QUALITY, as of {as_of}")
    print("=" * 98)
    header = (
        f"  {'#':>2} {'sym':<6}{'close':>9}{'score':>7}{'value':>7}{'qual':>7}"
        f"{'grow':>7}{'beta':>7}{'E/P':>7}{'ROE':>8}{'12m':>8}  {'sector':<20}"
    )
    print(header)
    for r in top.itertuples(index=False):
        beta_cell = f"{r.beta:.2f}{'?' if r.beta_weak else ' '}"
        roe = (
            f"{r.return_on_equity * 100:.1f}%" if pd.notna(r.return_on_equity) else "n/a"
        )
        print(
            f"  {r.rank:>2} {r.symbol:<6}{r.close:>9.2f}{r.score:>7.2f}"
            f"{r.value_z:>7.2f}{r.quality_z:>7.2f}{r.growth_z:>7.2f}"
            f"{beta_cell:>7}{r.earnings_yield * 100:>6.1f}%"
            f"{roe:>8}"
            f"{r.ret_12m * 100:>7.1f}%  {str(r.sector)[:20]:<20}"
        )
    n_weak = int(top["beta_weak"].sum())
    print(
        f"\n  ? = beta weakly identified (R-squared < 0.05): {n_weak}/{len(top)} here. "
        "\n  Market moves explain almost none of those returns, so the number is a\n"
        "  shrunk prior, not a measured sensitivity."
    )

    print("\n" + "=" * 98)
    print("CONCENTRATION INSIDE THE LIST")
    print("=" * 98)
    for label, col in (("sector", "sector"), ("correlation cluster", "cluster")):
        counts = top[col].value_counts()
        dupes = counts[counts > 1]
        if len(dupes):
            for key, n in dupes.items():
                members = ", ".join(sorted(top.loc[top[col] == key, "symbol"]))
                print(f"  {label} {key}: {n} names -- {members}")
        else:
            print(f"  no {label} repeated")
    print(
        f"\n  median beta in list: {top['beta'].median():.2f}   "
        f"universe median: {frame['beta'].median():.2f}"
    )
    print(f"  names above their 200d: {int((top['above_200d'] > 0).sum())}/{len(top)}")
    print(f"\n  full ranking written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
