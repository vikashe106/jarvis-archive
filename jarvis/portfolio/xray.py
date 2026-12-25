"""Portfolio X-ray: what the book actually holds, measured rather than described.

The question it answers is narrow: *given these positions, how is the risk
distributed?* Dollar weight is what an account statement shows; risk share is
what moves the account. A position that is 11% of the money can be 29% of the
variance, and nothing on a broker screen says so.

What it computes, all from stored daily bars:

  per holding   weight, annualised volatility, beta and correlation to the
                benchmark, share of portfolio variance, and that share divided
                by the holding's share of the analysed value
  per book      volatility and beta of the whole account (cash at zero) and of
                the invested sleeve alone, the largest eigenvalue's share of
                the correlation matrix (100% would be a single bet), and the
                effective number of positions (1/HHI)
  comparisons   1/N, minimum variance, and equal risk contribution, on the
                same holdings and the same covariance, beside the current mix
  expected move a one-sigma index move from VIX over 1, 5 and 21 trading days,
                and the account's own one-sigma move from its realised vol

Four rules keep it honest:

1. **No expected returns.** There is deliberately no maximum-Sharpe portfolio.
   It needs mean returns, the sample mean over six months is mostly noise, and
   on this account it put 100% in whichever holding had happened to rise. Every
   optimiser here uses only the covariance, which estimates on far less data.
2. **Insufficient history is excluded, never filled.** A holding with fewer than
   `min_obs` daily returns in the window is listed with its value and left out
   of the covariance, and the excluded share of the account is printed. Padding
   a six-day-old listing with interpolated prices would put a number on it that
   the data does not support.
3. **Stale prices refuse.** If any analysed series ends more than `max_lag`
   business days before the as-of date, `XRayStaleError` is raised rather than
   a report built on last week's market.
4. **Nothing here trades or recommends.** It reports. The optimiser columns are
   reference points for a human, not targets.

It is pure: the caller supplies positions, cash and a price frame. The CLI does
the reading (`jarvis xray`), so the arithmetic is testable on synthetic data with
known answers.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "BookStats",
    "HoldingInput",
    "HoldingXRay",
    "XRayReport",
    "XRayStaleError",
    "expected_move",
    "min_variance_weights",
    "risk_contributions",
    "risk_parity_weights",
    "xray",
]

TRADING_DAYS = 252
DEFAULT_WINDOW = 126  # about six months of trading days
DEFAULT_MIN_OBS = 60
DEFAULT_MAX_LAG = 3  # business days between the last bar and the as-of date
MOVE_HORIZONS = (("1 day", 1), ("1 week", 5), ("1 month", 21))


class XRayStaleError(RuntimeError):
    """A price series ends too long before the as-of date to describe today."""


@dataclass(frozen=True)
class HoldingInput:
    symbol: str
    quantity: float
    #: The broker's own mark, used only when the bar store has no price.
    broker_price: float | None = None


@dataclass
class HoldingXRay:
    symbol: str
    quantity: float
    price: float | None
    price_source: str  # "bars <date>", "broker", or "none"
    value: float | None
    weight: float | None  # of the whole account, cash included
    sector: str
    observations: int
    analysed: bool
    exclusion: str = ""
    volatility: float | None = None
    beta: float | None = None
    correlation: float | None = None
    risk_share: float | None = None
    #: risk_share / (this holding's share of the analysed value). 1.0 means the
    #: holding carries risk in proportion to its money; 2.0 means twice that.
    risk_ratio: float | None = None


@dataclass
class BookStats:
    account_volatility: float | None
    account_beta: float | None
    sleeve_volatility: float
    sleeve_beta: float
    analysed_weight: float | None  # share of the account inside the covariance
    excluded_weight: float | None  # holdings left out for lack of history or price
    top_eigen_share: float
    effective_positions: float | None


@dataclass
class Coverage:
    reported_value: float | None
    reconciliation_gap: float | None
    reconciled_value: float | None
    priced: float
    unpriced_symbols: list[str]
    unpriced: float | None
    other: dict[str, float]
    analysed: float
    excluded_priced: float
    dollar_coverage: float | None
    risk_coverage: float | None


@dataclass
class XRayReport:
    as_of: str
    total_value: float | None
    coverage: Coverage
    cash: float
    benchmark: str
    window_start: str
    window_end: str
    observations: int
    holdings: list[HoldingXRay]
    book: BookStats | None
    correlation: dict[str, dict[str, float]]
    benchmark_correlation: dict[str, dict[str, float]]
    optimisers: dict[str, dict[str, float]]
    optimiser_stats: dict[str, dict[str, float]]
    sector_weights: dict[str, float]
    vix: float | None
    vix_source: str
    moves: list[dict[str, float | str]]
    sources: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def render(self) -> str:
        return _render(self)


# ---------------------------------------------------------------------------
# The arithmetic. Each function is small enough to test against a hand answer.


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Each weight's share of portfolio variance: w_i (Σw)_i / w'Σw. Sums to 1."""
    w = np.asarray(weights, dtype=float)
    total = float(w @ cov @ w)
    if total <= 0:
        return np.full(len(w), np.nan)
    return w * (cov @ w) / total


def _long_only(objective, k: int, *, lower: float = 0.0) -> np.ndarray:
    from scipy.optimize import minimize

    x0 = np.full(k, 1.0 / k)
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(lower, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(result.x, 0.0, None)
    return w / w.sum()


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Long-only, fully invested minimum-variance weights."""
    return _long_only(lambda w: float(w @ cov @ w), len(cov))


def risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """Long-only equal-risk-contribution weights."""

    def spread(w: np.ndarray) -> float:
        rc = w * (cov @ w)
        return float(((rc - rc.mean()) ** 2).sum()) * 1e6

    return _long_only(spread, len(cov), lower=1e-6)


def expected_move(vix: float, days: int) -> float:
    """One-sigma fractional index move over `days` trading days implied by VIX."""
    return vix / 100.0 * math.sqrt(days / TRADING_DAYS)


# ---------------------------------------------------------------------------


def _business_lag(last: dt.date, as_of: dt.date) -> int:
    return int(np.busday_count(last, as_of)) if as_of > last else 0


def xray(
    holdings: list[HoldingInput],
    cash: float,
    closes: pd.DataFrame,
    *,
    benchmark: str = "SPY",
    references: tuple[str, ...] = (),
    sectors: dict[str, str] | None = None,
    window: int = DEFAULT_WINDOW,
    min_obs: int = DEFAULT_MIN_OBS,
    max_lag: int = DEFAULT_MAX_LAG,
    as_of: dt.date | None = None,
    vix: float | None = None,
    vix_source: str = "not supplied",
    sources: dict[str, str] | None = None,
    series_labels: dict[str, str] | None = None,
    reported_value: float | None = None,
    other: dict[str, float] | None = None,
) -> XRayReport:
    """Build the report.

    `closes` is indexed by date with one column per symbol: total-return
    adjusted closes for every holding the store has, the benchmark, and any
    `references` (sector ETFs to correlate against). Missing columns are fine;
    a missing benchmark is not.
    """
    if benchmark not in closes.columns or closes[benchmark].dropna().empty:
        raise ValueError(f"benchmark {benchmark} has no prices")
    closes = closes.where(np.isfinite(closes) & (closes > 0)).sort_index()
    closes.index = pd.to_datetime(closes.index)
    as_of = as_of or dt.date.today()
    sectors = sectors or {}
    labels = series_labels or {}
    notes: list[str] = []

    # --- freshness: every series that will be used must reach (nearly) today
    used = [h.symbol for h in holdings if h.symbol in closes.columns] + [benchmark]
    for sym in used:
        series = closes[sym].dropna()
        if series.empty:
            continue
        last = series.index[-1].date()
        lag = _business_lag(last, as_of)
        if lag > max_lag:
            raise XRayStaleError(
                f"{sym} prices end {last}, {lag} business days before {as_of} "
                f"(limit {max_lag}). Refresh the bars before reading this report."
            )

    end = closes[benchmark].dropna().index[-1]
    returns = closes.loc[:end].pct_change(fill_method=None).iloc[1:].tail(window)

    # --- value every holding
    rows: list[HoldingXRay] = []
    for h in holdings:
        series = closes[h.symbol].dropna() if h.symbol in closes.columns else pd.Series(dtype=float)
        if not series.empty:
            price = float(series.iloc[-1])
            src = f"{labels.get(h.symbol, 'bars')} {series.index[-1].date()}"
        elif h.broker_price and math.isfinite(h.broker_price) and h.broker_price > 0:
            price, src = float(h.broker_price), "broker"
        else:
            price, src = None, "none"
        obs = int(returns[h.symbol].notna().sum()) if h.symbol in returns.columns else 0
        rows.append(HoldingXRay(
            symbol=h.symbol, quantity=h.quantity, price=price, price_source=src,
            value=h.quantity * price if price is not None else None, weight=None,
            sector=sectors.get(h.symbol, "UNKNOWN"), observations=obs, analysed=False,
        ))

    other = {k: v for k, v in (other or {}).items() if v}
    priced = sum(r.value for r in rows if r.value is not None)
    unpriced = [r.symbol for r in rows if r.value is None]
    total = None if unpriced else cash + priced + sum(other.values())
    gap = total - reported_value if total is not None and reported_value is not None else None
    # Broker totals and independently rounded marks may differ by one cent.
    # Larger gaps can reflect different mark times or a missing exposure.
    if gap is not None and not math.isclose(total, reported_value, rel_tol=0, abs_tol=0.01000001):
        notes.append(f"Priced subtotal ${total:,.2f} differs from the broker total. "
                     "Reconcile marks and positions before using account weights or risk.")
        total = None
    for r in rows:
        if r.value is not None and total is not None and total > 0:
            r.weight = r.value / total
        if r.value is None:
            r.exclusion = "no price"
        elif r.observations < min_obs:
            r.exclusion = f"only {r.observations} daily returns (< {min_obs})"
        else:
            r.analysed = True
    if unpriced:
        notes.append("Unpriced: " + ", ".join(unpriced) + ". Total and account weights UNKNOWN.")
    if other:
        notes.append("Outside the covariance: " + ", ".join(other) + ".")

    analysed = [r for r in rows if r.analysed]
    sector_weights: dict[str, float] = {}
    for r in rows:
        if r.weight is not None:
            sector_weights[r.sector] = sector_weights.get(r.sector, 0.0) + r.weight
    if total is not None and total > 0:
        sector_weights["Cash"] = cash / total
        for name, value in other.items():
            sector_weights[name] = sector_weights.get(name, 0.0) + value / total

    names = [r.symbol for r in analysed]
    refs = [s for s in references if s in returns.columns and s != benchmark]
    # One column per symbol. A holding can also be the benchmark or a reference
    # (holding SPY, or SMH beside an SMH reference); listing it twice made every
    # lookup on it return two values.
    cols = list(dict.fromkeys([*names, benchmark, *refs]))
    panel = returns[cols].dropna() if names else pd.DataFrame()
    if len(panel) < min_obs:
        for r in analysed:
            r.analysed = False
            r.exclusion = "insufficient overlapping history"
        analysed = []
    dollars = sum(r.value for r in analysed)
    excluded = priced - dollars + sum(other.values())
    complete = bool(analysed and len(analysed) == len(rows) and not other and total and total > 0)
    coverage = Coverage(
        reported_value, gap, total, priced, unpriced, None if unpriced else 0.0,
        other, dollars, excluded, (cash + dollars) / total if total and total > 0 else None,
        1.0 if complete else None,
    )
    if not complete:
        notes.append("Account volatility, beta and moves UNKNOWN. Risk shares apply only to "
                     "analysed holdings. Excluded holdings may dominate account risk.")
    empty = XRayReport(
        as_of=str(as_of), total_value=total, coverage=coverage, cash=cash, benchmark=benchmark,
        window_start="", window_end="", observations=0, holdings=rows, book=None,
        correlation={}, benchmark_correlation={}, optimisers={}, optimiser_stats={},
        sector_weights=sector_weights, vix=vix, vix_source=vix_source, moves=[],
        sources=dict(sources or {}), notes=notes,
    )
    if len(names) == 0 or len(panel) < min_obs:
        notes.append("Not enough overlapping history to estimate a covariance.")
        return empty

    cov_all = panel.cov().values * TRADING_DAYS
    k = len(names)
    cov = cov_all[:k, :k]
    b = cols.index(benchmark)
    bench_var = cov_all[b, b]
    betas = cov_all[:k, b] / bench_var
    vols = np.sqrt(np.diag(cov))
    corr = panel.corr()

    w_sleeve = np.array([r.value for r in analysed]) / dollars
    w_acct = w_sleeve * (dollars / total) if total and total > 0 else None
    rc = risk_contributions(w_sleeve, cov)
    for i, r in enumerate(analysed):
        r.volatility = float(vols[i])
        r.beta = float(betas[i])
        r.correlation = float(corr.loc[r.symbol, benchmark])
        r.risk_share = float(rc[i])
        r.risk_ratio = float(rc[i] / w_sleeve[i]) if w_sleeve[i] > 0 else None

    eig = np.linalg.eigvalsh(corr.loc[names, names].values)
    held_weights = np.array([r.weight for r in rows if r.weight])
    hhi = float(((held_weights / held_weights.sum()) ** 2).sum()) if held_weights.size else None
    book = BookStats(
        account_volatility=float(math.sqrt(w_acct @ cov @ w_acct)) if complete else None,
        account_beta=float(w_acct @ betas) if complete else None,
        sleeve_volatility=float(math.sqrt(w_sleeve @ cov @ w_sleeve)),
        sleeve_beta=float(w_sleeve @ betas),
        analysed_weight=float(w_acct.sum()) if w_acct is not None else None,
        excluded_weight=excluded / total if total and total > 0 else None,
        top_eigen_share=float(eig.max() / eig.sum()),
        effective_positions=1.0 / hhi if hhi and not other else None,
    )

    optimisers: dict[str, dict[str, float]] = {"current": dict(zip(names, w_sleeve, strict=True))}
    if k >= 2:
        optimisers["1/N"] = dict(zip(names, np.full(k, 1.0 / k), strict=True))
        optimisers["min variance"] = dict(zip(names, min_variance_weights(cov), strict=True))
        optimisers["equal risk"] = dict(zip(names, risk_parity_weights(cov), strict=True))
    stats: dict[str, dict[str, float]] = {}
    for label, weights in optimisers.items():
        w = np.array([weights[n] for n in names])
        stats[label] = {"volatility": float(math.sqrt(w @ cov @ w)), "beta": float(w @ betas)}

    moves: list[dict[str, float | str]] = []
    for label, days in MOVE_HORIZONS if complete else ():
        row: dict[str, float | str] = {
            "horizon": label,
            "days": days,
            "account_realised": total * book.account_volatility * math.sqrt(days / TRADING_DAYS),
        }
        if vix is not None:
            m = expected_move(vix, days)
            row["index_pct"] = m
            row["account_beta_scaled"] = total * m * book.account_beta
        moves.append(row)

    return XRayReport(
        as_of=str(as_of), total_value=total, coverage=coverage, cash=cash, benchmark=benchmark,
        window_start=str(panel.index[0].date()), window_end=str(panel.index[-1].date()),
        observations=len(panel), holdings=rows, book=book,
        correlation={a: {b: float(corr.loc[a, b]) for b in names} for a in names},
        benchmark_correlation={a: {b: float(corr.loc[a, b]) for b in [benchmark, *refs]}
                               for a in names},
        optimisers=optimisers, optimiser_stats=stats, sector_weights=sector_weights,
        vix=vix, vix_source=vix_source, moves=moves, sources=dict(sources or {}), notes=notes,
    )


# ---------------------------------------------------------------------------


def _pct(x: float | None, digits: int = 1) -> str:
    return "UNKNOWN" if x is None else f"{x * 100:.{digits}f}%"


def _num(x: float | None, digits: int = 2) -> str:
    return "UNKNOWN" if x is None else f"{x:.{digits}f}"


def _render(rep: XRayReport) -> str:
    out: list[str] = []
    def money(value):
        return "UNKNOWN" if value is None else f"${value:,.2f}"

    c = rep.coverage
    out.append(f"as of {rep.as_of}   reconciled total {money(rep.total_value)}   cash ${rep.cash:,.2f}"
               f" ({_pct(rep.cash / rep.total_value if rep.total_value else None)})")
    if c.reported_value is not None:
        out.append(f"broker total {money(c.reported_value)}   difference at report prices "
                   f"{money(c.reconciliation_gap)}")
    out.append(f"priced holdings {money(c.priced)}   unpriced {money(c.unpriced)} "
               f"({len(c.unpriced_symbols)} names)   other assets {money(sum(c.other.values()))}")
    out.append(f"analysed {money(c.analysed)}   excluded (known) {money(c.excluded_priced)}"
               + (" plus unpriced holdings" if c.unpriced_symbols else ""))
    out.append(f"dollar coverage (including cash) {_pct(c.dollar_coverage)}   "
               f"risk coverage {_pct(c.risk_coverage)}")
    if rep.window_start:
        out.append(f"window {rep.window_start} .. {rep.window_end}, {rep.observations} "
                   f"daily returns, benchmark {rep.benchmark}")
    out.append("")
    out.append(f"{'symbol':<7}{'value':>11}{'weight':>8}{'vol':>8}{'beta':>7}"
               f"{'corr':>7}{'risk':>8}{'risk/$':>8}  sector")
    for r in sorted(rep.holdings, key=lambda h: -(h.value or 0)):
        value = "UNKNOWN" if r.value is None else f"${r.value:,.2f}"
        def na(text: str) -> str:
            return "-" if text == "UNKNOWN" else text

        line = (f"{r.symbol:<7}{value:>11}{_pct(r.weight):>8}{na(_pct(r.volatility, 0)):>8}"
                f"{na(_num(r.beta)):>7}{na(_num(r.correlation)):>7}{na(_pct(r.risk_share, 0)):>8}"
                f"{(_num(r.risk_ratio, 1) + 'x') if r.risk_ratio else '':>8}  {r.sector}")
        if not r.analysed:
            line += f"   [excluded: {r.exclusion}]"
        out.append(line)
    out.append("  vol = annualised; risk = share of the analysed holdings' variance;")
    out.append("  risk/$ = that share divided by the holding's share of analysed value")
    out.append("  - = not estimated: the holding is excluded from the risk figures")

    b = rep.book
    if b is None:
        out.extend(["", *rep.notes])
        return "\n".join(out)
    out.append("")
    if b.account_beta is not None:
        out.append(f"account   vol {_pct(b.account_volatility)}/yr   beta {b.account_beta:.2f}"
                   f"   (cash counted at zero)")
    out.append(f"invested  vol {_pct(b.sleeve_volatility)}/yr   beta {b.sleeve_beta:.2f}"
               f"   (analysed holdings only, rescaled to 100%)")
    out.append(f"largest correlation eigenvalue: {_pct(b.top_eigen_share, 0)} of the total"
               f" (100% = one single bet)")
    if b.effective_positions is not None:
        out.append(f"effective number of positions (1/HHI): {b.effective_positions:.1f}")
    if b.excluded_weight is not None and b.excluded_weight > 0:
        out.append(f"excluded from the risk figures: {_pct(b.excluded_weight)} of the account")

    names = list(rep.correlation)
    if len(names) > 1:
        out.append("")
        out.append("correlation (daily returns)")
        cols = names + [c for c in next(iter(rep.benchmark_correlation.values())) if c]
        out.append(" " * 7 + "".join(f"{c:>7}" for c in cols))
        for a in names:
            vals = [rep.correlation[a][c] for c in names] + list(rep.benchmark_correlation[a].values())
            out.append(f"{a:<7}" + "".join(f"{v:>7.2f}" for v in vals))

    if len(rep.optimisers) > 1:
        out.append("")
        out.append("same holdings, other weightings (covariance only; no return forecasts)")
        labels = list(rep.optimisers)
        out.append(f"{'':<7}" + "".join(f"{lab:>14}" for lab in labels))
        for n in names:
            out.append(f"{n:<7}" + "".join(f"{_pct(rep.optimisers[lab][n], 0):>14}" for lab in labels))
        out.append(f"{'vol':<7}" + "".join(
            f"{_pct(rep.optimiser_stats[lab]['volatility']):>14}" for lab in labels))
        out.append(f"{'beta':<7}" + "".join(
            f"{rep.optimiser_stats[lab]['beta']:>14.2f}" for lab in labels))
        out.append("  reference points, not targets: they assume the last six months'")
        out.append("  covariance holds, and min variance ignores everything but risk")

    if rep.moves:
        out.append("")
        vix = f"VIX {rep.vix:.2f} ({rep.vix_source})" if rep.vix is not None else "VIX UNKNOWN"
        out.append(f"one-sigma moves   {vix}")
        for m in rep.moves:
            line = f"  {m['horizon']:<8} account (own vol) +/-${m['account_realised']:,.0f}"
            if "index_pct" in m:
                line += (f"   index +/-{m['index_pct'] * 100:.2f}%"
                         f"   account at beta {b.account_beta:.2f} +/-${m['account_beta_scaled']:,.0f}")
            out.append(line)
        out.append("  roughly 2 days in 3 land inside one sigma; 1 in 20 lands outside two")

        out.append("")
        out.append("sector weights (of the account)")
        for s, w in sorted(rep.sector_weights.items(), key=lambda kv: -kv[1]):
            out.append(f"  {s:<24}{_pct(w):>8}")

    if rep.sources:
        out.append("")
        out.append("sources")
        for k, v in rep.sources.items():
            out.append(f"  {k}: {v}")
    if rep.notes:
        out.append("")
        out.extend(rep.notes)
    return "\n".join(out)
