"""
Tax-lot awareness foundation (NOT tax advice).

Robinhood's read-only integration here does not expose per-lot cost basis, so
this module works from a manually-maintained CSV (export from the RH app or
fill the template). It computes, per lot:
    - market value, unrealized gain/loss ($ and %)
    - holding period in days
    - short-term vs long-term (the 365-day line)
and flags:
    - long-term gain   (selling realizes LT cap gains — usually preferable)
    - short-term gain  (selling realizes ST gains — taxed as ordinary income)
    - tax-loss-harvest candidate (unrealized loss you could realize to offset)
    - wash-sale risk   (a TLH sale is disallowed if you bought the same/
                        substantially-identical security within +/-30 days)

DISCLAIMER: educational decision-support only. Not tax advice. Cost basis and
wash-sale determinations must be confirmed against your broker's 1099-B and a
qualified professional before you act.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, date, timedelta
from pathlib import Path

import pandas as pd

LOT_COLUMNS = ["account", "ticker", "purchase_date", "shares",
               "cost_basis_per_share"]
TEMPLATE_PATH = Path.home() / "tax_lots_template.csv"
LONG_TERM_DAYS = 365
WASH_SALE_DAYS = 30
DISCLAIMER = ("DISCLAIMER: educational only, NOT tax advice. Confirm cost "
              "basis / wash sales against your 1099-B and a professional.")


@dataclass
class LotIssue:
    row: int
    reason: str


def write_template(path: Path = TEMPLATE_PATH) -> Path:
    sample = pd.DataFrame([
        {"account": "robinhood_taxable", "ticker": "QQQ",
         "purchase_date": "2026-06-11", "shares": 0.0086,
         "cost_basis_per_share": 693.73},
        {"account": "robinhood_taxable", "ticker": "XLE",
         "purchase_date": "2026-06-11", "shares": 0.0617,
         "cost_basis_per_share": 58.27},
    ])
    path.write_text(sample.to_csv(index=False))
    return path


def load_lots(path: Path) -> tuple[pd.DataFrame, list[LotIssue]]:
    """Load + validate lots. Returns (clean_df, issues). Invalid rows are
    dropped from clean_df and recorded in issues — never silently coerced."""
    issues: list[LotIssue] = []
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run write_template() first.")
    df = pd.read_csv(path)

    missing = [c for c in LOT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    good_rows = []
    for i, row in df.iterrows():
        try:
            pd_date = datetime.strptime(str(row["purchase_date"]), "%Y-%m-%d").date()
            shares = float(row["shares"])
            if pd.isna(row["ticker"]):
                raise ValueError("blank ticker")
            tkr = str(row["ticker"]).strip().upper()
            if not tkr or tkr == "NAN" or shares <= 0:
                raise ValueError("blank ticker or non-positive shares")
            if pd_date > date.today():
                raise ValueError("purchase_date in the future")
            # Cost basis MAY be missing — keep the lot but mark tax impact
            # unavailable rather than dropping it (you still see the holding).
            try:
                cps = float(row["cost_basis_per_share"])
                if cps <= 0:
                    cps = float("nan")
            except (TypeError, ValueError):
                cps = float("nan")
            good_rows.append({"account": str(row["account"]).strip(),
                              "ticker": tkr, "purchase_date": pd_date,
                              "shares": shares, "cost_basis_per_share": cps})
        except Exception as e:
            issues.append(LotIssue(int(i), str(e)))
    return pd.DataFrame(good_rows), issues


def _live_prices(tickers: list[str]) -> dict[str, float]:
    try:
        import yfinance as yf
        data = yf.download(tickers, period="5d", auto_adjust=True,
                           progress=False, threads=False, group_by="ticker")
        out = {}
        for t in tickers:
            try:
                if hasattr(data.columns, "levels") and t in data.columns.levels[0]:
                    out[t] = float(data[t]["Close"].dropna().iloc[-1])
                else:
                    out[t] = float(data["Close"].dropna().iloc[-1])
            except Exception:
                pass
        return out
    except Exception:
        return {}


def enrich(lots: pd.DataFrame,
           prices: dict[str, float] | None = None,
           as_of: date | None = None) -> pd.DataFrame:
    """Add valuation + holding-period + term columns. prices=None -> fetch."""
    if lots.empty:
        return lots.assign(market_value=[], unrealized_gl=[], term=[])
    as_of = as_of or date.today()
    if prices is None:
        prices = _live_prices(sorted(lots["ticker"].unique()))

    df = lots.copy()
    df["total_cost"] = df["shares"] * df["cost_basis_per_share"]
    df["current_price"] = df["ticker"].map(prices)
    df["market_value"] = df["shares"] * df["current_price"]
    df["unrealized_gl"] = df["market_value"] - df["total_cost"]
    df["unrealized_pct"] = df["unrealized_gl"] / df["total_cost"]
    df["holding_days"] = df["purchase_date"].map(lambda d: (as_of - d).days)
    df["term"] = df["holding_days"].map(
        lambda d: "long" if d > LONG_TERM_DAYS else "short")
    return df


def flag_lots(df: pd.DataFrame,
              recent_buys: dict[str, date] | None = None) -> pd.DataFrame:
    """Add a 'flag' and 'wash_sale_risk' column. recent_buys maps ticker ->
    most recent purchase date (for wash-sale window detection)."""
    recent_buys = recent_buys or {}
    if df.empty:
        return df.assign(flag=[], wash_sale_risk=[])

    today = date.today()

    def classify(row):
        if pd.isna(row.get("cost_basis_per_share")):
            return "cost_basis_missing"      # tax impact unavailable
        if pd.isna(row.get("unrealized_gl")):
            return "no_price"
        if row["unrealized_gl"] < 0:
            return "tlh_candidate"
        return "long_term_gain" if row["term"] == "long" else "short_term_gain"

    def wash(row):
        # A loss sale is disallowed if a same-ticker buy sits within +/-30 days.
        if row.get("unrealized_gl", 0) is None or row.get("unrealized_gl", 0) >= 0:
            return ""
        last_buy = recent_buys.get(row["ticker"])
        # The lot's own purchase counts: selling a <30-day-old losing lot and
        # rebuying (or having just bought another lot) triggers the rule.
        candidates = [d for d in [last_buy, row["purchase_date"]] if d]
        for d in candidates:
            if abs((today - d).days) <= WASH_SALE_DAYS:
                return f"buy within {WASH_SALE_DAYS}d ({d}) — wash-sale window"
        return ""

    df = df.copy()
    df["flag"] = df.apply(classify, axis=1)
    df["wash_sale_risk"] = df.apply(wash, axis=1)
    return df


def report(df: pd.DataFrame) -> str:
    if df.empty:
        return "  No valid lots to report."
    lines = [f"  {'Acct':<16}{'Tkr':<6}{'Shares':>9}{'Cost':>9}{'MktVal':>9}"
             f"{'Unrl G/L':>10}{'Term':>6}  Flag"]
    lines.append("  " + "-" * 78)
    for _, r in df.iterrows():
        gl = f"${r['unrealized_gl']:+.2f}" if pd.notna(r['unrealized_gl']) else "   n/a"
        mv = f"${r['market_value']:.2f}" if pd.notna(r['market_value']) else "  n/a"
        lines.append(
            f"  {r['account'][:15]:<16}{r['ticker']:<6}{r['shares']:>9.4f}"
            f"${r['total_cost']:>8.2f}{mv:>9}{gl:>10}{r['term']:>6}  {r['flag']}"
            + (f"  [{r['wash_sale_risk']}]" if r.get('wash_sale_risk') else ""))
    tlh = df[df["flag"] == "tlh_candidate"]
    if len(tlh):
        tot = tlh["unrealized_gl"].sum()
        lines.append(f"\n  TLH candidates: {len(tlh)} lot(s), "
                     f"${tot:+.2f} harvestable loss "
                     f"(check wash-sale flags before acting).")
    lines.append(f"\n  {DISCLAIMER}")
    return "\n".join(lines)


def main() -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--lots", default=str(Path.home() / "tax_lots.csv"))
    p.add_argument("--init", action="store_true",
                   help="write a template CSV and exit")
    args = p.parse_args()

    if args.init:
        path = write_template()
        print(f"Template written to {path}. Fill it and rerun without --init.")
        return 0

    path = Path(args.lots)
    if not path.exists():
        print(f"No lots file at {path}. Run with --init for a template.")
        return 1
    lots, issues = load_lots(path)
    if issues:
        print("Skipped invalid rows:")
        for it in issues:
            print(f"  row {it.row}: {it.reason}")
    df = flag_lots(enrich(lots))
    print(report(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
