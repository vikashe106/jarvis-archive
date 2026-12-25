"""
Journal outcome engine — research accountability without paper trading.

For each journaled proposal that has aged enough, compute REAL forward results
from actual prices: 3d/1w/2w/1m returns, max favorable/adverse excursion, and
whether T1/T2/stop/time-stop were hit, plus excess return vs SPY/QQQ/sector.
Then aggregate by Swing Setup Score bucket so we can see whether high scores
actually did better. Small buckets are labeled "immature track record".

This NEVER invents outcomes — a proposal too recent to evaluate is skipped and
labeled pending. Prices are fetched; nothing is fabricated.

Usage: python3 swing_outcomes.py            # evaluate journal + bucket report
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import swing_journal as sj

HORIZON_DAYS = {"r3d": 3, "r1w": 5, "r2w": 10, "r1m": 21}
MIN_BUCKET_N = 10               # below this -> "immature"
SECTOR_FOR = {"NVDA": "SMH", "AVGO": "SMH", "AMD": "SMH", "SMH": "SMH",
              "MSFT": "XLK", "AAPL": "XLK", "META": "XLK", "GOOGL": "XLK",
              "AMZN": "XLK", "NFLX": "XLK", "TSLA": "XLK", "PLTR": "XLK",
              "XLE": "XLE", "XLF": "XLF", "XLV": "XLV", "HIMS": "XLV"}


def _download(tickers, start, end):
    import yfinance as yf
    raw = yf.download(sorted(set(tickers)), start=start, end=end,
                      auto_adjust=True, progress=False, threads=False,
                      group_by="ticker")
    return raw


def _series(raw, sym, field="Close"):
    try:
        if hasattr(raw.columns, "levels"):
            return raw[sym][field].dropna()
        return raw[field].dropna()
    except Exception:
        return pd.Series(dtype=float)


def evaluate(df: pd.DataFrame | None = None, as_of: datetime | None = None,
             prices: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """Return the journal with outcome columns filled where data has matured.
    Pass `prices` (ticker -> close Series) to evaluate without network (tests).
    """
    j = df if df is not None else sj.load_journal()
    if j.empty:
        return j
    as_of = as_of or datetime.today()

    j = j.copy()
    j["ts"] = pd.to_datetime(j["timestamp"], errors="coerce")

    if prices is not None:
        get_close = lambda sym: prices.get(sym, pd.Series(dtype=float))
    else:
        tickers = set(j["ticker"].dropna()) | {"SPY", "QQQ"} | set(SECTOR_FOR.values())
        start = (j["ts"].min() - timedelta(days=5)).strftime("%Y-%m-%d")
        raw = _download(tickers, start, as_of.strftime("%Y-%m-%d"))
        get_close = lambda sym: _series(raw, sym)
    spy = get_close("SPY"); qqq = get_close("QQQ")

    rows = []
    for _, r in j.iterrows():
        out = {k: r[k] for k in j.columns if not k.startswith("r")}
        px = get_close(r["ticker"])
        sig_date = r["ts"]
        if px.empty or pd.isna(sig_date):
            out["outcome_status"] = "no_price"
            rows.append(out); continue
        after = px[px.index > sig_date]
        if after.empty:
            out["outcome_status"] = "pending"; rows.append(out); continue
        entry_idx = after.index[0]
        # Prefer the actual fill price; fall back to simulating from the next bar
        raw_ep = r.get("entry_price")
        entry = (float(raw_ep)
                 if pd.notna(raw_ep) and str(raw_ep).strip() not in ("", "nan")
                 else float(after.iloc[0]))
        fwd = px[px.index >= entry_idx]

        matured = (as_of.date() - entry_idx.date()).days
        # forward returns (only where enough bars exist)
        for name, n in HORIZON_DAYS.items():
            out[name] = (float(fwd.iloc[n] / entry - 1)
                         if len(fwd) > n else np.nan)
        # MAE / MFE over the 1-month window (or available)
        window = fwd.iloc[1:HORIZON_DAYS["r1m"] + 1]
        if not window.empty:
            out["mfe"] = float(window.max() / entry - 1)
            out["mae"] = float(window.min() / entry - 1)
        else:
            out["mfe"] = out["mae"] = np.nan
        # hit target/stop within window (using journaled levels)
        t1, t2, stop = r.get("target1"), r.get("target2"), r.get("stop")
        hi = window.max() if not window.empty else np.nan
        lo = window.min() if not window.empty else np.nan
        out["hit_t1"] = bool(not np.isnan(hi) and pd.notna(t1) and hi >= t1)
        out["hit_t2"] = bool(not np.isnan(hi) and pd.notna(t2) and hi >= t2)
        out["hit_stop"] = bool(not np.isnan(lo) and pd.notna(stop) and lo <= stop)
        out["time_stop"] = bool(len(fwd) > HORIZON_DAYS["r1m"]
                                and not out["hit_t1"] and not out["hit_stop"])
        # excess vs SPY/QQQ/sector over 1 week
        def excess(bench):
            b = bench[bench.index >= entry_idx]
            if len(b) > 5 and len(fwd) > 5 and not np.isnan(out["r1w"]):
                return out["r1w"] - float(b.iloc[5] / b.iloc[0] - 1)
            return np.nan
        out["excess_spy_1w"] = excess(spy)
        out["excess_qqq_1w"] = excess(qqq)
        sec = SECTOR_FOR.get(r["ticker"])
        out["excess_sector_1w"] = excess(get_close(sec)) if sec else np.nan
        out["outcome_status"] = "evaluated" if matured >= 21 else f"partial({matured}d)"
        rows.append(out)
    return pd.DataFrame(rows)


def _bucket(score):
    if pd.isna(score):
        return "n/a"
    s = float(score)
    return ("85-100" if s >= 85 else "75-84" if s >= 75 else
            "65-74" if s >= 65 else "50-64" if s >= 50 else "<50")


def score_bucket_report(ev: pd.DataFrame) -> str:
    if ev.empty or "r1w" not in ev.columns:
        return "  No evaluated outcomes yet (journal empty or all pending)."
    ev = ev.copy()
    ev["bucket"] = ev["swing_score"].map(_bucket)
    order = ["85-100", "75-84", "65-74", "50-64", "<50"]
    L = [f"  {'Bucket':<8}{'n':>4}{'avg1w':>8}{'med1w':>8}{'win%':>7}"
         f"{'T1hit':>7}{'stophit':>8}{'MFE':>7}{'MAE':>7}{'exSPY':>8}"]
    L.append("  " + "-" * 72)
    for b in order:
        sub = ev[(ev["bucket"] == b) & ev["r1w"].notna()]
        if sub.empty:
            continue
        n = len(sub)
        avg = sub["r1w"].mean(); med = sub["r1w"].median()
        win = (sub["r1w"] > 0).mean()
        t1 = sub["hit_t1"].mean() if "hit_t1" in sub else np.nan
        sp = sub["hit_stop"].mean() if "hit_stop" in sub else np.nan
        mfe = sub["mfe"].mean(); mae = sub["mae"].mean()
        ex = sub["excess_spy_1w"].mean()
        flag = "  ⚠ immature" if n < MIN_BUCKET_N else ""
        L.append(f"  {b:<8}{n:>4}{avg:>+7.1%}{med:>+8.1%}{win:>6.0%}"
                 f"{t1:>6.0%}{sp:>7.0%}{mfe:>+7.1%}{mae:>+7.1%}{ex:>+8.1%}{flag}")
    total = len(ev[ev["r1w"].notna()])
    L.append(f"\n  Evaluated rows: {total}. "
             + ("Sample is small — treat as directional, not proven."
                if total < 30 else "Track record maturing."))
    return "\n".join(L)


def update_journal(path=None, prices=None, as_of=None) -> pd.DataFrame:
    """Evaluate aged proposals and PERSIST outcome columns back to the journal,
    preserving the original proposal details (auditable)."""
    path = path or sj.JOURNAL
    df = sj.load_journal(path)
    if df.empty:
        return df
    ev = evaluate(df, as_of=as_of, prices=prices)
    # drop the helper 'ts' column before writing
    ev = ev.drop(columns=[c for c in ("ts",) if c in ev.columns])
    ev.to_csv(path, index=False)
    return ev


def summary(ev: pd.DataFrame) -> dict:
    if ev.empty:
        return {"total": 0}
    s = {"total": len(ev)}
    st = ev.get("outcome_status", pd.Series(dtype=str)).astype(str)
    s["pending"] = int(st.str.startswith(("pending", "no_price")).sum())
    s["evaluated"] = int(st.str.startswith(("evaluated", "partial")).sum())
    tk = ev.get("taken", pd.Series(dtype=str)).astype(str).str.lower()
    s["taken"] = int((tk == "yes").sum())
    s["not_taken"] = int((tk == "no").sum())
    done = ev[ev.get("r1w").notna()] if "r1w" in ev.columns else ev.iloc[0:0]
    if len(done):
        by_setup = done.groupby("setup_type")["r1w"].mean().sort_values()
        s["best_setup"] = (by_setup.index[-1], round(float(by_setup.iloc[-1]), 4))
        s["worst_setup"] = (by_setup.index[0], round(float(by_setup.iloc[0]), 4))
        stopped = done[done.get("hit_stop") == True]
        if len(stopped):
            s["common_failure_setup"] = stopped["setup_type"].mode().iloc[0]
        s["evaluated_with_returns"] = len(done)
        s["immature"] = len(done) < 30
    return s


def format_summary(s: dict) -> str:
    if s.get("total", 0) == 0:
        return "  Journal empty — no proposals to evaluate yet."
    L = [f"  Proposals: {s['total']} total | {s.get('evaluated',0)} evaluated | "
         f"{s.get('pending',0)} pending",
         f"  Marked: {s.get('taken',0)} taken / {s.get('not_taken',0)} not-taken"]
    if "best_setup" in s:
        L.append(f"  Best setup (1w avg): {s['best_setup'][0]} "
                 f"({s['best_setup'][1]:+.1%})  |  Worst: {s['worst_setup'][0]} "
                 f"({s['worst_setup'][1]:+.1%})")
    if "common_failure_setup" in s:
        L.append(f"  Most common stopped-out setup: {s['common_failure_setup']}")
    if s.get("immature"):
        L.append(f"  ⚠ Only {s.get('evaluated_with_returns',0)} evaluated — "
                 f"immature track record (<30); treat as directional.")
    return "\n".join(L)


def main() -> int:
    if "--update" in sys.argv:
        ev = update_journal()
        if ev.empty:
            print("Journal empty — nothing to update."); return 0
        print("Outcomes persisted to journal.\n")
        print(format_summary(summary(ev)))
        print("\nScore-bucket performance (1-week forward):")
        print(score_bucket_report(ev))
        return 0
    ev = evaluate()
    if ev.empty:
        print("Journal is empty. Generate proposals first "
              "(trade_proposal.py logs them).")
        return 0
    print(format_summary(summary(ev)))
    cols = ["timestamp", "ticker", "verdict", "swing_score", "r1w", "r1m",
            "hit_t1", "hit_stop", "outcome_status"]
    have = [c for c in cols if c in ev.columns]
    print("\nRecent evaluated proposals:")
    print(ev[have].tail(8).to_string(index=False))
    print("\nScore-bucket performance (1-week forward):")
    print(score_bucket_report(ev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
