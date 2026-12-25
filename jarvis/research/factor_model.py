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

**The verdict is stated in words, not left to the reader.** An alpha whose
interval spans zero while the factor betas are large and significant means the
strategy is a repackaging of exposures available for a few basis points, and
saying so plainly is the whole point.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "FACTOR_NAMES",
    "jkp_factor_set",
    "FactorAttribution",
    "FactorSet",
    "attribute",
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
    return FactorSet(base.join(jkp, how="inner"))


@dataclass
class FactorSet:
    """Daily factor returns, indexed by date. All in decimal, not percent."""

    frame: pd.DataFrame

    def available(self) -> list[str]:
        base = [f for f in FACTOR_NAMES if f in self.frame.columns]
        return base + sorted(c for c in self.frame.columns if str(c).startswith("JKP_"))

    def aligned(
        self, dates: list[dt.date], factors: list[str] | None = None
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
        """Factor matrix and risk-free rate for the dates that exist in both.

        Returns the positions that survived alignment so the caller can drop the
        same rows from its own series. Silently dropping a strategy return whose
        factor date is missing would misalign every subsequent observation, and
        the regression would still run and still produce a number.
        """
        names = factors or self.available()
        rows: list[list[float]] = []
        risk_free: list[float] = []
        kept: list[int] = []
        index = self.frame.index
        for position, date in enumerate(dates):
            if date not in index:
                continue
            row = self.frame.loc[date]
            values = [float(row[name]) for name in names]
            if not all(np.isfinite(v) for v in values):
                continue
            rows.append(values)
            risk_free.append(float(row.get("RF", 0.0)))
            kept.append(position)
        if not rows:
            return np.empty((0, len(names))), np.empty(0), names, []
        return np.asarray(rows), np.asarray(risk_free), names, kept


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

    mean_return: float = 0.0
    mean_excess_over_market: float = 0.0

    alpha: float = 0.0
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
            if loaded:
                names = ", ".join(f"{k} {v:+.2f}" for k, v in loaded.items())
                return (
                    "NO ALPHA. The return is explained by factor exposure "
                    f"({names}). This is not skill; it is a portfolio of "
                    "exposures obtainable through index funds at a fraction of "
                    "the cost and effort."
                )
            return (
                "NO ALPHA and no significant factor loading either. The return "
                "is indistinguishable from noise."
            )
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
        lines = [
            "FACTOR ATTRIBUTION",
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

    matrix, risk_free, names, kept = factor_set.aligned(dates, factors)
    attribution = FactorAttribution(
        periods_per_year=periods_per_year,
        n_observations=len(kept),
        factors=names,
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
