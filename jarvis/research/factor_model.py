"""Factor attribution: separating alpha from exposure you could have bought.

Section 46 of the mandate draws a line this module exists to enforce. A return
is not alpha. A return above a benchmark is not alpha either. Alpha is what
survives after the known factor exposures are priced, and almost everything that
looks like skill in a backtest is a factor loading wearing a costume.

The immediate application is a result this project produced and reported before
this module existed. The largest market-cap decile beat SPY 52.5% of the time
with +0.84% monthly excess, and that was recorded as a supported hypothesis. It
is also, exactly, a negative loading on SMB -- the size factor -- over a decade
in which large beat small. Whether any of it is alpha is a question this module
answers and the raw comparison cannot.

**Standard errors are Newey-West, not ordinary least squares.** Strategy
residuals are autocorrelated and heteroskedastic, and the OLS standard error is
consequently too small, which inflates every t-statistic on alpha. Using the
plain one is how a factor loading gets published as a discovery.

Exploratory estimates require separate selection and multiplicity checks.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "FACTOR_NAMES",
    "FactorAttribution",
    "FactorSet",
    "attribute",
    "jkp_factor_set",
    "newey_west_ols",
]

# Fama-French five factors plus momentum. RF is the risk-free rate and is
# subtracted from the strategy return rather than used as a regressor.
FACTOR_NAMES: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")

_INTERPRETATION = {
    "Mkt-RF": "market beta -- available for a few basis points in any index fund",
    "SMB": "size: positive means tilted small, negative means tilted large",
    "HML": "value: positive means tilted cheap, negative means tilted growth",
    "RMW": "profitability: positive means tilted to profitable firms",
    "CMA": "investment: positive means tilted to conservative investment",
    "Mom": "momentum: positive means tilted to recent winners",
}
for _theme in ("accruals", "debt_issuance", "investment", "low_leverage", "low_risk", "momentum",
               "profit_growth", "profitability", "quality", "seasonality", "size", "short_term_reversal", "value"):
    _INTERPRETATION[f"JKP_{_theme}"] = (f"JKP {_theme.replace('_', ' ')} theme: positive means tilted the "
                                        "way the theme's long side is")


def jkp_factor_set(fama_french: pd.DataFrame, jkp: pd.DataFrame) -> FactorSet:
    """Market (Mkt-RF) and RF from Fama-French, plus the 13 JKP themes.

    Kept separate from the FF5+Mom set rather than stacked on it: JKP's value,
    size, momentum, profitability and investment themes overlap HML, SMB, Mom,
    RMW and CMA, and regressing on both would split one exposure across two
    collinear columns and make every loading uninterpretable. Dates are the
    intersection of the two files (JKP's ends earlier; see its metadata).
    """
    base = fama_french[["Mkt-RF", "RF"]]
    names = ("Mkt-RF", *sorted(c for c in jkp if c.startswith("JKP_")))
    return FactorSet(base.join(jkp, how="inner"), names)


@dataclass
class FactorSet:
    """Daily factor returns, indexed by date. All in decimal, not percent."""

    frame: pd.DataFrame
    default_factors: tuple[str, ...] = FACTOR_NAMES

    def available(self) -> list[str]:
        base = [f for f in FACTOR_NAMES if f in self.frame.columns]
        return base + sorted(c for c in self.frame.columns if str(c).startswith("JKP_"))

    def aligned(
        self, dates: list[dt.date], factors: list[str] | None = None, *, returns_are_excess: bool = False
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
        """Factor matrix and risk-free rate for the dates that exist in both.

        Returns the positions that survived alignment so the caller can drop the
        same rows from its own series. Silently dropping a strategy return whose
        factor date is missing would misalign every subsequent observation, and
        the regression would still run and still produce a number.
        """
        names = list(self.default_factors if factors is None else factors)
        if not names or len(set(names)) != len(names) or "RF" in names:
            raise ValueError("Expected distinct explanatory factors excluding RF")
        columns = names if returns_are_excess else [*names, "RF"]
        missing = set(columns) - set(self.frame)
        if missing:
            raise ValueError(f"Missing required factor columns {sorted(missing)}")
        frame = self.frame[columns].copy()
        frame.index = pd.to_datetime(frame.index).normalize()
        target = pd.to_datetime(dates).normalize()
        if (not frame.index.is_unique or not target.is_unique or not frame.columns.is_unique
                or frame.index.hasnans or target.hasnans or not target.is_monotonic_increasing):
            raise ValueError("Invalid or duplicate dates or factors, or unordered strategy returns")
        data = frame.reindex(target).to_numpy(dtype=float, na_value=np.nan)
        kept = np.flatnonzero(np.isfinite(data).all(axis=1)).tolist()
        rf = np.zeros(len(kept)) if returns_are_excess else data[kept, -1]
        return data[kept, :len(names)], rf, names, kept


def newey_west_ols(
    y: np.ndarray, X: np.ndarray, lags: int | None = None
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """OLS with heteroskedasticity- and autocorrelation-consistent errors.

    Returns coefficients, their standard errors, R-squared and the lag count.
    A constant is NOT added here; the caller supplies it, so it is always
    visible which column is the intercept.
    """
    n, k = X.shape
    if n <= k:
        raise ValueError(f"{n} observations cannot fit {k} parameters")

    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ coefficients

    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum(residuals**2)) / total if total > 0 else 0.0

    if lags is None:
        # Newey-West rule of thumb.
        lags = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lags = max(0, min(lags, n - 2))

    xtx_inv = np.linalg.pinv(X.T @ X)
    weighted = X * residuals[:, None]
    meat = weighted.T @ weighted
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)  # Bartlett kernel
        gamma = weighted[lag:].T @ weighted[:-lag]
        meat += weight * (gamma + gamma.T)

    covariance = xtx_inv @ meat @ xtx_inv
    errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return coefficients, errors, r_squared, lags


@dataclass
class FactorAttribution:
    """What a strategy's return actually was, once exposures are priced."""

    periods_per_year: float
    n_observations: int
    factors: list[str]

    matched_dates: tuple[dt.date, ...] = ()
    mean_return: float = float("nan")
    mean_excess_over_market: float = 0.0

    alpha: float = float("nan")
    alpha_stderr: float = 0.0
    alpha_t: float = 0.0
    alpha_p: float = 1.0
    alpha_ci: tuple[float, float] = (0.0, 0.0)

    betas: dict[str, float] = field(default_factory=dict)
    beta_t: dict[str, float] = field(default_factory=dict)
    r_squared: float = 0.0
    lags_used: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def annualised_alpha(self) -> float:
        return self.alpha * self.periods_per_year

    @property
    def alpha_is_significant(self) -> bool:
        """Interval excludes zero. Note the interval, not the point estimate."""
        return self.alpha_ci[0] > 0 or self.alpha_ci[1] < 0

    @property
    def significant_betas(self) -> dict[str, float]:
        return {
            name: value
            for name, value in self.betas.items()
            if abs(self.beta_t.get(name, 0.0)) > 2.0
        }

    def verdict(self) -> str:
        """The distinction section 46 insists on, in one paragraph."""
        loaded = self.significant_betas
        if self.n_observations < 30:
            return (
                f"UNASSESSABLE: {self.n_observations} observations cannot "
                "support a factor regression."
            )
        if not self.alpha_is_significant:
            if not loaded:
                return "NO ALPHA DETECTED. The estimate is statistically indistinguishable from noise in this sample."
            return "NO ALPHA DETECTED. The interval includes zero. The true effect remains uncertain."
        direction = "positive" if self.alpha > 0 else "NEGATIVE"
        annual = self.annualised_alpha
        base = (
            f"{direction.upper()} ALPHA of {self.alpha:+.4%} per period "
            f"({annual:+.2%} annualised), interval "
            f"[{self.alpha_ci[0]:+.4%}, {self.alpha_ci[1]:+.4%}], t={self.alpha_t:+.2f}."
        )
        if loaded:
            names = ", ".join(f"{k} {v:+.2f}" for k, v in loaded.items())
            base += (
                f" It carries significant exposure to {names}, so the alpha is "
                "what remains after those are priced -- not the headline return."
            )
        return base

    def render(self) -> str:
        if self.n_observations < 30:
            return "\n".join([self.verdict(), *self.notes])
        lines = [
            "FACTOR ATTRIBUTION (exploratory)",
            f"  model               {', '.join(self.factors)}",
            "=" * 72,
            f"  observations        {self.n_observations}",
            f"  mean return         {self.mean_return:+.4%} per period",
            f"  excess over market  {self.mean_excess_over_market:+.4%} per period",
            "",
            f"  alpha               {self.alpha:+.4%} per period "
            f"({self.annualised_alpha:+.2%} annualised)",
            f"  alpha 95% CI        [{self.alpha_ci[0]:+.4%}, {self.alpha_ci[1]:+.4%}]",
            f"  alpha t (HAC)       {self.alpha_t:+.2f}   p={self.alpha_p:.4f}",
            f"  R-squared           {self.r_squared:.3f}",
            f"  NW lags             {self.lags_used}",
            "",
            "  factor loadings:",
        ]
        for name in self.factors:
            beta = self.betas.get(name, 0.0)
            t = self.beta_t.get(name, 0.0)
            mark = " *" if abs(t) > 2.0 else "  "
            lines.append(
                f"    {name:<8} {beta:+7.3f}  t={t:+6.2f}{mark}  "
                f"{_INTERPRETATION.get(name, '')}"
            )
        lines.extend(["", f"VERDICT: {self.verdict()}"])
        lines.extend(f"  note  {n}" for n in self.notes)
        return "\n".join(lines)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def attribute(
    returns: np.ndarray,
    dates: list[dt.date],
    factor_set: FactorSet,
    *,
    periods_per_year: float = 252.0,
    factors: list[str] | None = None,
    returns_are_excess: bool = False,
) -> FactorAttribution:
    """Regress a strategy's returns on the factors and report what is left.

    `returns` are the strategy's own returns, one per date. The risk-free rate
    is subtracted unless `returns_are_excess` says it already has been --
    regressing a raw return on excess factors puts the risk-free rate into the
    intercept and inflates alpha by roughly the cash rate, which over a decade
    is not a small error.
    """
    y_raw = np.asarray(returns, dtype="float64")
    if y_raw.size != len(dates):
        raise ValueError(f"{y_raw.size} returns for {len(dates)} dates")

    if y_raw.ndim != 1 or not np.isfinite(y_raw).all():
        raise ValueError("Strategy returns must be a finite one-dimensional series")
    matrix, risk_free, names, kept = factor_set.aligned(
        dates, factors, returns_are_excess=returns_are_excess,
    )
    attribution = FactorAttribution(
        periods_per_year=periods_per_year,
        n_observations=len(kept),
        factors=names,
        matched_dates=tuple(dates[i] for i in kept),
    )
    if kept:
        attribution.notes.append(
            f"Matched {dates[kept[0]]} to {dates[kept[-1]]} out of {dates[0]} to {dates[-1]}. "
            f"Excluded {kept[0]} leading, {kept[-1] - kept[0] + 1 - len(kept)} interior, "
            f"{len(dates) - 1 - kept[-1]} trailing observations."
        )
    if len(kept) < 30:
        attribution.notes.append(
            f"only {len(kept)} of {len(dates)} dates matched the factor file"
        )
        return attribution

    y = y_raw[kept]
    attribution.mean_return = float(np.mean(y))
    if not returns_are_excess:
        y = y - risk_free
    if "Mkt-RF" in names:
        market = matrix[:, names.index("Mkt-RF")]
        attribution.mean_excess_over_market = float(np.mean(y - market))

    design = np.column_stack([np.ones(len(y)), matrix])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Factor design is rank deficient")
    coefficients, errors, r_squared, lags = newey_west_ols(y, design)

    alpha, alpha_error = float(coefficients[0]), float(errors[0])
    t_stat = alpha / alpha_error if alpha_error > 0 else 0.0
    attribution.alpha = alpha
    attribution.alpha_stderr = alpha_error
    attribution.alpha_t = t_stat
    attribution.alpha_p = 2.0 * (1.0 - _normal_cdf(abs(t_stat)))
    attribution.alpha_ci = (
        alpha - 1.96 * alpha_error,
        alpha + 1.96 * alpha_error,
    )
    attribution.betas = {
        name: float(coefficients[i + 1]) for i, name in enumerate(names)
    }
    attribution.beta_t = {
        name: float(coefficients[i + 1] / errors[i + 1]) if errors[i + 1] > 0 else 0.0
        for i, name in enumerate(names)
    }
    attribution.r_squared = r_squared
    attribution.lags_used = lags

    if len(kept) < len(dates):
        attribution.notes.append(
            f"{len(dates) - len(kept)} dates had no factor data and were dropped"
        )
    return attribution
