"""
Earnings estimate-revision / SUE / PEAD engine (current snapshot via yfinance).

Rationale: post-earnings-announcement drift and estimate-revision momentum are
among the few effects with real academic support — markets UNDER-react to
earnings news and analyst revisions, and prices drift in that direction for
weeks. This is a genuinely different idea from the technical breakout filters
that already failed OOS.

THE HONEST CONSTRAINT (read this):
  Free data (yfinance) gives only a CURRENT SNAPSHOT — today's revision counts,
  today's consensus, the latest reported surprise. It does NOT give POINT-IN-TIME
  history of estimates/revisions. Therefore this engine is a CONVICTION / CONTEXT
  signal, explicitly flagged `current_snapshot_only`. You CANNOT honestly
  backtest PEAD/SUE alpha with it. A real backtest needs a point-in-time estimate
  database (e.g. FMP 'analyst-estimates' history, Zacks, or I/B/E/S) — see
  `data_needed_for_backtest()`.

Pure scoring is network-free + tested; `analyze` is the live wrapper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import valuation as val

PEAD_WINDOW_DAYS = 14          # a fresh report within this many days = active PEAD window
MIN_SUE_HISTORY = 4            # quarters of surprise history needed for a SUE z-score


@dataclass
class RevisionSignal:
    ticker: str
    revision_score: float            # 0-100 (current-snapshot revision momentum)
    sue: float | None                # standardized unexpected earnings (approx z), or None
    latest_surprise_pct: float | None
    days_since_earnings: int | None
    pead_candidate: str              # yes | watch | no | unavailable
    hold_window: str
    eps_up_30d: int | None
    eps_down_30d: int | None
    fwd_growth: float | None
    data_quality: str                # ok | partial | unavailable
    backtestable: str                # current_snapshot_only | unavailable
    explanation: list = field(default_factory=list)


def data_needed_for_backtest() -> str:
    return ("Point-in-time estimate history is required for a real PEAD/SUE "
            "backtest (today's revision counts can't be replayed historically). "
            "Sources: FMP 'analyst-estimates' history (paid), Zacks, or I/B/E/S. "
            "Until then this signal is current-snapshot conviction context only.")


def _sue_from_surprises(surprises: list[float]) -> float | None:
    """Rough SUE: latest surprise%% z-scored by the std of prior surprises. NOT a
    true I/B/E/S SUE (which uses the dispersion of analyst estimates), but an
    honest free-data approximation. Needs >= MIN_SUE_HISTORY quarters."""
    s = [x for x in surprises if x is not None and x == x]
    if len(s) < MIN_SUE_HISTORY:
        return None
    latest, prior = s[0], s[1:]
    mu = sum(prior) / len(prior)
    var = sum((x - mu) ** 2 for x in prior) / max(len(prior) - 1, 1)
    sd = math.sqrt(var)
    if sd <= 1e-9:
        return None
    return (latest - mu) / sd


def score_revisions(eps_up: int | None, eps_down: int | None,
                    fwd_growth: float | None, latest_surprise: float | None,
                    sue: float | None) -> tuple[float, str, list]:
    """Pure 0-100 revision-momentum score from current-snapshot inputs.
    Returns (score, data_quality, explanation)."""
    expl = []
    if eps_up is None and eps_down is None:
        return 0.0, "unavailable", ["No analyst revision data available."]
    up, dn = eps_up or 0, eps_down or 0
    total = up + dn
    if total == 0:
        score = 40.0                       # neutral-ish, low conviction
        expl.append("No 30-day estimate revisions logged — neutral.")
    else:
        ratio = up / total
        score = 30 + 50 * ratio            # all-up -> 80 base, all-down -> 30
        score += min(10, 2 * math.log1p(total))   # more revisions = more conviction
        expl.append(f"30d revisions {up}↑/{dn}↓ "
                    f"({'net up' if up > dn else 'net down' if dn > up else 'flat'}).")
    if fwd_growth is not None:
        if fwd_growth > 0.15:
            score += 5; expl.append(f"forward growth est {fwd_growth:.0%} (strong).")
        elif fwd_growth < 0:
            score -= 8; expl.append(f"forward growth est {fwd_growth:.0%} (declining).")
    if latest_surprise is not None:
        if latest_surprise > 0:
            score += 4; expl.append(f"last report beat by {latest_surprise:.0f}%.")
        elif latest_surprise < 0:
            score -= 6; expl.append(f"last report MISSED by {abs(latest_surprise):.0f}%.")
    if sue is not None:
        expl.append(f"approx SUE z={sue:+.1f} "
                    f"({'positive' if sue > 0 else 'negative'} vs own history).")
        score += max(-8, min(8, 4 * sue))
    score = float(max(0.0, min(100.0, score)))
    return score, "ok", expl


def _classify_pead(days_since: int | None, surprise: float | None,
                   eps_up: int | None, eps_down: int | None) -> str:
    if days_since is None:
        return "unavailable"
    if days_since > PEAD_WINDOW_DAYS:
        return "watch"                    # no active drift window right now
    # active window: needs a positive surprise AND non-negative revisions to qualify
    if surprise is not None and surprise > 0 and (eps_up or 0) >= (eps_down or 0):
        return "yes"
    if surprise is not None and surprise < 0:
        return "no"
    return "watch"


def analyze(ticker: str, f: val.Fundamentals | None = None,
            earnings_dates=None, info=None) -> RevisionSignal:
    """Live: pull current revision snapshot + latest surprise + days-since-earnings.
    Pass f/earnings_dates to compute without network (tests)."""
    f = f or val.fetch_fundamentals(ticker, info=info)
    if f is None:
        return RevisionSignal(ticker.upper(), 0.0, None, None, None, "unavailable",
                              "n/a", None, None, None, "unavailable",
                              "unavailable", ["Could not fetch fundamentals."])
    # latest surprise + days since earnings + SUE from earnings history
    latest_surprise = days_since = sue = None
    if earnings_dates is None:
        try:
            import yfinance as yf
            earnings_dates = yf.Ticker(ticker).get_earnings_dates(limit=12)
        except Exception:
            earnings_dates = None
    if earnings_dates is not None and not getattr(earnings_dates, "empty", True):
        scol = next((c for c in earnings_dates.columns if "surprise" in c.lower()), None)
        rcol = next((c for c in earnings_dates.columns if "reported" in c.lower()), None)
        now = datetime.now()
        past = []
        for idx, row in earnings_dates.iterrows():
            try:
                dt = idx.to_pydatetime().replace(tzinfo=None)
            except Exception:
                continue
            reported = row.get(rcol) if rcol else None
            if dt <= now and reported is not None and reported == reported:
                past.append((dt, row.get(scol) if scol else None))
        if past:
            past.sort(key=lambda x: x[0], reverse=True)
            days_since = (now - past[0][0]).days
            latest_surprise = past[0][1] if past[0][1] == past[0][1] else None
            sue = _sue_from_surprises([p[1] for p in past])

    score, dq, expl = score_revisions(f.eps_up_30d, f.eps_down_30d,
                                      f.fwd1y_growth, latest_surprise, sue)
    pead = _classify_pead(days_since, latest_surprise, f.eps_up_30d, f.eps_down_30d)
    if pead == "yes":
        expl.append(f"Fresh report {days_since}d ago + positive surprise → "
                    "active PEAD drift window.")
    hold = "2-8 weeks (drift horizon)" if pead in ("yes", "watch") else "n/a"
    expl.append("⚠ current snapshot — NOT point-in-time; cannot be backtested. "
                + data_needed_for_backtest())
    return RevisionSignal(
        ticker=ticker.upper(), revision_score=score, sue=sue,
        latest_surprise_pct=latest_surprise, days_since_earnings=days_since,
        pead_candidate=pead, hold_window=hold, eps_up_30d=f.eps_up_30d,
        eps_down_30d=f.eps_down_30d, fwd_growth=f.fwd1y_growth, data_quality=dq,
        backtestable="current_snapshot_only" if dq == "ok" else "unavailable",
        explanation=expl)


def format_signal(s: RevisionSignal) -> str:
    L = [f"  EARNINGS REVISIONS / SUE — {s.ticker}   revision score {s.revision_score:.0f}/100"
         f"   [{s.data_quality}]",
         f"  PEAD candidate: {s.pead_candidate.upper()}"
         + (f" | last earnings {s.days_since_earnings}d ago" if s.days_since_earnings is not None else "")
         + (f" | surprise {s.latest_surprise_pct:+.0f}%" if s.latest_surprise_pct is not None else "")
         + (f" | SUE z={s.sue:+.1f}" if s.sue is not None else "")
         + f" | hold {s.hold_window}",
         f"  backtestable: {s.backtestable}"]
    L += [f"    - {x}" for x in s.explanation]
    return "\n".join(L)


def main() -> int:
    import sys
    tk = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    print(format_signal(analyze(tk)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
