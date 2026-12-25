"""
Open-risk aggregation + new-trade gating.

Knows when you already have too much swing risk on. Sums per-trade risk (the $
you'd lose if each open position hit its stop) across open positions, by ticker
and by sector, and compares to the active swing profile's caps. New proposals
are then allowed / reduced / blocked. If a market regime is risk-off, new risk
is tightened further.

Open positions come from: manual entry, journaled proposals marked "taken", or
(optionally) Robinhood read-only positions. Nothing here trades.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import swing_config as scfg

# A book that LOOKS diversified (many tickers/sectors) but whose names move
# together is really one concentrated bet — and correlations spike toward 1 in
# exactly the selloffs where it matters. So correlation is used to TIGHTEN the
# gate (flag hidden concentration), never to relax the conservative linear cap.
HIGH_CORR = 0.65        # avg pairwise ρ at/above which the book is "clustered"


@dataclass
class OpenPosition:
    ticker: str
    entry: float
    stop: float | None        # None -> stop unknown (risk can't be computed)
    shares: float
    sector: str = ""
    source: str = "manual"

    @property
    def risk_known(self) -> bool:
        return self.stop is not None

    @property
    def risk_dollars(self) -> float | None:
        if self.stop is None:
            return None
        return max(0.0, (self.entry - self.stop) * self.shares)


@dataclass
class OpenRiskState:
    bankroll: float
    total_risk_dollars: float
    total_risk_frac: float
    n_positions: int
    risk_by_ticker: dict
    risk_by_sector: dict
    max_sector_frac: float
    new_trade_permission: str      # allowed|reduced|blocked
    size_multiplier: float         # applied to a new proposal's size
    reasons: list[str] = field(default_factory=list)
    incomplete: bool = False
    # Correlation-aware view (None when prices unavailable):
    corr_adjusted_risk: float | None = None   # sqrt(r' C r), ≤ linear sum
    diversification_ratio: float | None = None  # linear / corr-adjusted (≥1)
    effective_bets: float | None = None        # (Σr)² / r'Cr  (→1 if all ρ=1)
    avg_correlation: float | None = None
    corr_available: bool = False


def _sector(ticker: str) -> str:
    # Use the swing taxonomy (SECTOR_GROUP) the scanner itself groups by — NOT
    # the allocator's ETF-oriented SECTOR_MAP, which is incomplete for single
    # swing names (e.g. AMD was missing -> "Other"), silently defeating the
    # sector-concentration cap. SECTOR_GROUP covers every watchlist name.
    return scfg.SECTOR_GROUP.get(ticker, "other")


def _correlation_view(known: list[OpenPosition], prices: dict | None):
    """Combine per-position $-risk under the recent return-correlation matrix.

    Returns (corr_risk, div_ratio, effective_bets, avg_corr) or None when prices
    are missing/insufficient. corr_risk = sqrt(r' C r): equals the linear sum
    when everything is perfectly correlated, and shrinks toward the quadratic
    sum as positions decorrelate. A missing pairwise ρ is treated as 1.0
    (conservative — assume correlated when unknown)."""
    if not prices or len(known) < 2:
        return None
    import pandas as pd
    tickers = [p.ticker for p in known]
    rets = {}
    for tk in set(tickers):
        s = prices.get(tk)
        if s is not None and len(s.dropna()) > 20:
            rets[tk] = s.dropna().pct_change().dropna()
    if len(rets) < 2:
        return None
    frame = pd.DataFrame({tk: rets[tk] for tk in rets}).dropna()
    if len(frame) < 20:
        return None
    corr = frame.corr()
    r = np.array([p.risk_dollars for p in known], dtype=float)
    n = len(known)
    C = np.ones((n, n))
    for a in range(n):
        for b in range(n):
            ta, tb = tickers[a], tickers[b]
            v = corr.loc[ta, tb] if (ta in corr.index and tb in corr.index) else np.nan
            C[a, b] = 1.0 if (isinstance(v, float) and np.isnan(v)) else float(v)
    var = float(r @ C @ r)
    lin = float(r.sum())
    corr_risk = float(np.sqrt(max(var, 0.0)))
    div_ratio = lin / corr_risk if corr_risk > 0 else 1.0
    eff_bets = (lin ** 2) / var if var > 0 else float(n)
    offdiag = [C[a, b] for a in range(n) for b in range(n) if a != b]
    avg_corr = float(np.mean(offdiag)) if offdiag else float("nan")
    return corr_risk, div_ratio, eff_bets, avg_corr


def aggregate(positions: list[OpenPosition], bankroll: float,
              profile: scfg.SwingProfile | None = None,
              market_bias: str = "bullish",
              prices: dict | None = None) -> OpenRiskState:
    profile = profile or scfg.get_active_swing_profile()
    reasons = []
    incomplete = bankroll <= 0

    for p in positions:
        if not p.sector:
            p.sector = _sector(p.ticker)

    known = [p for p in positions if p.risk_known]
    unknown = [p for p in positions if not p.risk_known]
    total = sum(p.risk_dollars for p in known)
    by_tkr: dict[str, float] = {}
    by_sec: dict[str, float] = {}
    for p in known:
        by_tkr[p.ticker] = by_tkr.get(p.ticker, 0.0) + p.risk_dollars
        by_sec[p.sector] = by_sec.get(p.sector, 0.0) + p.risk_dollars

    frac = total / bankroll if bankroll > 0 else 0.0
    max_sec_frac = (max(by_sec.values()) / bankroll) if (by_sec and bankroll > 0) else 0.0

    perm = "allowed"; mult = 1.0

    if frac >= profile.max_total_open_risk:
        perm = "blocked"; mult = 0.0
        reasons.append(f"open risk {frac:.1%} ≥ cap {profile.max_total_open_risk:.1%} "
                       f"— no new trades")
    elif frac >= 0.75 * profile.max_total_open_risk:
        perm = "reduced"; mult = 0.5
        reasons.append(f"open risk {frac:.1%} near cap "
                       f"{profile.max_total_open_risk:.1%} — half size")

    if len(positions) >= profile.max_open_positions:
        perm = "blocked"; mult = 0.0
        reasons.append(f"{len(positions)} open ≥ max {profile.max_open_positions}")

    if max_sec_frac > profile.max_sector_concentration:
        if perm != "blocked":
            perm = "reduced"; mult = min(mult, 0.5)
        reasons.append(f"sector concentration {max_sec_frac:.1%} > cap "
                       f"{profile.max_sector_concentration:.1%}")

    if market_bias in ("bearish", "choppy") and perm == "allowed":
        perm = "reduced"; mult = min(mult, 0.5)
        reasons.append(f"market {market_bias} — reduce new risk")

    # Correlation view: catch hidden concentration a per-ticker/sector count
    # misses. If the open names move together, the "diversification" is fake.
    cv = _correlation_view(known, prices)
    corr_risk = div_ratio = eff_bets = avg_corr = None
    corr_available = cv is not None
    if cv is not None:
        corr_risk, div_ratio, eff_bets, avg_corr = cv
        if avg_corr >= HIGH_CORR and len(known) >= 2:
            reasons.append(
                f"positions highly correlated (avg ρ {avg_corr:.2f}; "
                f"~{eff_bets:.1f} effective bets across {len(known)} names) — "
                f"apparent diversification is illusory, treat as concentrated")
            if perm == "allowed":
                perm = "reduced"; mult = min(mult, 0.5)
    elif len(known) >= 2:
        reasons.append("correlation view unavailable (no price history passed) "
                       "— diversification not verified; risk shown is the "
                       "worst-case linear sum")

    if unknown:
        names = ", ".join(p.ticker for p in unknown)
        reasons.append(f"⚠ {len(unknown)} position(s) with UNKNOWN stop "
                       f"({names}) — risk not counted; add a stop. "
                       f"Treating as reduced until resolved.")
        if perm == "allowed":
            perm = "reduced"; mult = min(mult, 0.5)
    if not positions and not incomplete:
        reasons.append("no open positions — full risk budget available")
    if incomplete:
        perm, mult = "blocked", 0.0
        reasons.append("bankroll UNKNOWN — open risk incomplete")

    return OpenRiskState(
        bankroll=bankroll, total_risk_dollars=round(total, 2),
        total_risk_frac=round(frac, 4), n_positions=len(positions),
        risk_by_ticker={k: round(v, 2) for k, v in by_tkr.items()},
        risk_by_sector={k: round(v, 2) for k, v in by_sec.items()},
        max_sector_frac=round(max_sec_frac, 4),
        new_trade_permission=perm, size_multiplier=mult,
        reasons=reasons, incomplete=incomplete or bool(unknown),
        corr_adjusted_risk=round(corr_risk, 2) if corr_risk is not None else None,
        diversification_ratio=round(div_ratio, 2) if div_ratio is not None else None,
        effective_bets=round(eff_bets, 2) if eff_bets is not None else None,
        avg_correlation=round(avg_corr, 3) if avg_corr is not None else None,
        corr_available=corr_available,
    )


def fetch_prices(tickers, days: int = 90) -> dict:
    """Fetch recent daily closes for the correlation view (live convenience).
    Returns {ticker: Series}; empty on failure (correlation then 'unavailable',
    never fabricated)."""
    try:
        import yfinance as yf
        from datetime import datetime, timedelta
        tickers = sorted({t for t in tickers if t})
        if not tickers:
            return {}
        end = datetime.today(); start = end - timedelta(days=days * 2)
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                          progress=False, threads=False, group_by="ticker")
        out = {}
        for t in tickers:
            try:
                out[t] = raw[t]["Close"].dropna() if len(tickers) > 1 else raw["Close"].dropna()
            except Exception:
                continue
        return out
    except Exception:
        return {}


def from_journal_taken(bankroll: float, profile=None, market_bias="bullish",
                       prices: dict | None = None, df=None):
    """Build open-risk from journaled proposals marked taken=yes. Pass `df` to
    use an already-loaded journal (so callers don't re-read disk inconsistently)."""
    import swing_journal as sj
    df = sj.load_journal() if df is None else df
    positions = []
    if not df.empty:
        taken = df[df.get("taken", "").astype(str).str.lower() == "yes"]
        for _, r in taken.iterrows():
            try:
                entry = float(r["entry_high"]); stop = float(r["stop"])
                risk_d = float(r["max_dollar_risk"])
                shares = risk_d / (entry - stop) if entry > stop else 0.0
                positions.append(OpenPosition(r["ticker"], entry, stop, shares))
            except Exception:
                continue
    return aggregate(positions, bankroll, profile, market_bias, prices=prices)


def from_manual_csv(path, bankroll: float, profile=None, market_bias="bullish",
                    prices: dict | None = None) -> OpenRiskState:
    """Read open positions from a CSV: ticker,shares,entry[,stop]. A blank stop
    -> unknown risk. `prices` optionally overrides entry as current price."""
    import csv as _csv
    from pathlib import Path as _P
    positions = []
    p = _P(path)
    if p.exists():
        with p.open() as f:
            for row in _csv.DictReader(f):
                try:
                    tk = row["ticker"].strip().upper()
                    shares = float(row["shares"])
                    entry = float(row.get("entry") or 0) or (
                        prices.get(tk) if prices else 0)
                    stop = row.get("stop")
                    stop = float(stop) if stop not in (None, "", "nan") else None
                    positions.append(OpenPosition(tk, entry, stop, shares,
                                                  source="manual_csv"))
                except Exception:
                    continue
    return aggregate(positions, bankroll, profile, market_bias, prices=prices)


def from_robinhood_export(bankroll: float, profile=None, market_bias="bullish",
                          path=None, prices: dict | None = None) -> OpenRiskState:
    """Read READ-ONLY positions from a JSON export Claude can write from the
    Robinhood MCP (~/.rh_positions.json). Accepts either a bare list
    [{ticker,shares,average_cost|cost_basis,current_price|price,stop?}] or the
    {"as_of":..,"positions":[...]} wrapper daily_state.write_state() actually
    writes -- both shapes are real, in-use producers of this file. No
    execution, no order placement. Falls back to an 'unavailable' state if the
    file is absent."""
    import json as _json
    from pathlib import Path as _P
    path = _P(path or (_P.home() / ".rh_positions.json"))
    if not path.exists():
        st = aggregate([], bankroll, profile, market_bias)
        st.reasons.append("Robinhood positions unavailable (no ~/.rh_positions.json; "
                          "have Claude export read-only positions there).")
        st.incomplete = True
        return st
    positions = []
    try:
        raw = _json.loads(path.read_text())
        rows = raw.get("positions", []) if isinstance(raw, dict) else raw
        for r in rows:
            tk = str(r["ticker"]).upper()
            shares = float(r.get("shares", 0))
            entry = float(r.get("average_cost") or r.get("cost_basis")
                         or r.get("current_price") or r.get("price") or 0)
            stop = r.get("stop")
            stop = float(stop) if stop not in (None, "", "nan") else None
            if shares > 0:
                positions.append(OpenPosition(tk, entry, stop, shares,
                                              source="robinhood_ro"))
    except Exception as e:
        st = aggregate([], bankroll, profile, market_bias)
        st.reasons.append(f"Robinhood export parse error: {e}")
        st.incomplete = True
        return st
    return aggregate(positions, bankroll, profile, market_bias, prices=prices)


def format_state(s: OpenRiskState) -> str:
    if s.bankroll <= 0:
        return "  OPEN RISK: UNKNOWN (capital unavailable). New trades: BLOCKED"
    L = [f"  OPEN RISK: ${s.total_risk_dollars} ({s.total_risk_frac:.1%} of "
         f"${s.bankroll:,.0f}) across {s.n_positions} position(s)",
         f"  New trades: {s.new_trade_permission.upper()}  "
         f"(size x{s.size_multiplier:.2f})"]
    if s.risk_by_sector:
        secs = ", ".join(f"{k} ${v}" for k, v in s.risk_by_sector.items())
        L.append(f"  By sector: {secs}")
    if s.corr_available:
        L.append(f"  Correlation-adjusted risk: ${s.corr_adjusted_risk} "
                 f"(vs ${s.total_risk_dollars} linear) | "
                 f"{s.effective_bets} effective bets | avg ρ {s.avg_correlation}")
    for r in s.reasons:
        L.append(f"    - {r}")
    return "\n".join(L)


if __name__ == "__main__":
    demo = [OpenPosition("NVDA", 200, 190, 5), OpenPosition("AMD", 150, 142, 6),
            OpenPosition("SMH", 250, 240, 4)]
    print(format_state(aggregate(demo, bankroll=10000,
                                 profile=scfg.SWING_PROFILES["balanced_swing"])))
