"""Price the candidates, run the tests, apply the five-test gate.

**The unit of observation is the signal date, not the trade.** Trades entered
on the same session share that session's market, so they are not independent;
and trades whose holding windows overlap share several. Every test below runs
on one number per entry date -- the mean net excess return of that date's
trades -- so the cluster is the date, and the dependence across neighbouring
dates is handled by a block bootstrap whose block is at least the holding
period and a Newey-West variance whose lag is at least the holding period.

**Every test has a pre-registered threshold in the spec**, and the gate reads
those thresholds; nothing here is tuned after the fact. A category that could
not be assessed (too few events, too few dates) counts as a failure, as it does
in `decision/assurance.py`.

**Passing is not adoption.** The best a spec can earn here is a ledger entry
that says it passed. Promotion is a human edit to `strategy_registry.yaml`.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from jarvis.research.models import walk_forward_splits
from jarvis.research.signal_lab.data import Panel
from jarvis.research.signal_lab.signals import Candidates
from jarvis.research.signal_lab.spec import SignalSpec
from jarvis.research.validation import deflated_sharpe_ratio, normal_cdf
from jarvis.statistics.bootstrap import (
    bootstrap_statistic,
    mean_statistic,
    optimal_block_length,
)
from jarvis.statistics.multiple_testing import holm
from jarvis.statistics.significance import effective_sample_size, newey_west_variance

__all__ = ["GateResult", "LabResult", "Trades", "build_trades", "evaluate"]

# A gross move this large inside a swing horizon is far likelier to be an
# adjustment fault than a trade. The split bug produced "+5,689,428,100% per
# trade"; this is the tripwire that would have caught it on the first run.
SPLIT_BUG_CANARY = 5.0


@dataclass
class Trades:
    frame: pd.DataFrame  # one row per trade
    dropped: Counter
    exited_early: int

    @property
    def empty(self) -> bool:
        return self.frame.empty


def _window_returns(panel: Panel, columns: np.ndarray, entry: int,
                    exit_: int) -> tuple[np.ndarray, np.ndarray]:
    """Open of `entry` to the last close in [entry, exit_], per column.

    A name that stops printing before the planned exit is closed at its last
    print: that is the delisting the survivorship-complete store exists to
    keep, and dropping it would bias every result upward. Returns (returns,
    exited_early flags); NaN where the entry open or every close is missing.
    """
    opens = panel.adj_open[entry, columns]
    block = panel.adj_close[entry: exit_ + 1][:, columns]
    finite = np.isfinite(block)
    any_close = finite.any(axis=0)
    # Row of the last finite close in each column.
    last_row = block.shape[0] - 1 - np.argmax(finite[::-1], axis=0)
    last_close = block[last_row, np.arange(block.shape[1])]
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = last_close / opens - 1.0
    bad = ~np.isfinite(opens) | (opens <= 0) | ~any_close
    returns = np.where(bad, np.nan, returns)
    early = any_close & (last_row < block.shape[0] - 1)
    return returns, early


def build_trades(spec: SignalSpec, panel: Panel, candidates: Candidates,
                 eligible: np.ndarray) -> Trades:
    dropped = Counter(candidates.dropped)
    horizon = spec.trade.horizon_sessions
    cost = spec.costs.round_trip_bps / 1e4
    stress = spec.costs.stress_round_trip_bps / 1e4
    last = panel.dates.size - 1
    start = pd.Timestamp(spec.period_start)
    end = pd.Timestamp(spec.period_end)

    order = np.lexsort((candidates.signal_idx, candidates.columns))
    kept_entry: dict[int, int] = {}
    rows: list[dict[str, Any]] = []
    exited_early = 0
    for k in order:
        j = int(candidates.columns[k])
        s = int(candidates.signal_idx[k])
        entry = s + 1
        exit_ = entry + horizon - 1
        if exit_ > last:
            dropped["horizon_beyond_data"] += 1
            continue
        entry_date = panel.dates[entry]
        if entry_date < start or entry_date > end:
            dropped["entry_outside_period"] += 1
            continue
        if not eligible[s, j]:
            dropped["failed_raw_liquidity_floors"] += 1
            continue
        previous = kept_entry.get(j)
        gap = spec.trade.one_event_per_symbol_within
        if previous is not None and gap and entry - previous < gap:
            dropped["overlaps_previous_event_same_symbol"] += 1
            continue
        returns, early = _window_returns(panel, np.array([j]), entry, exit_)
        gross = float(returns[0])
        if not math.isfinite(gross):
            dropped["unpriced_at_entry_or_exit"] += 1
            continue
        bench_open = panel.bench_open[entry]
        bench_close = panel.bench_close[exit_]
        if not (np.isfinite(bench_open) and np.isfinite(bench_close)) or bench_open <= 0:
            dropped["benchmark_unpriced"] += 1
            continue
        bench = float(bench_close / bench_open - 1.0)
        kept_entry[j] = entry
        exited_early += int(early[0])
        rows.append({
            "symbol": panel.symbols[j],
            "column": j,
            "signal_idx": s,
            "entry_idx": entry,
            "entry_date": entry_date,
            "gross": gross,
            "benchmark": bench,
            "excess": gross - bench,
            "net": gross - bench - cost,
            "net_stress": gross - bench - stress,
        })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["entry_date", "symbol"]).reset_index(drop=True)
    return Trades(frame=frame, dropped=dropped, exited_early=exited_early)


# -- statistics ---------------------------------------------------------------


def plain(value: Any) -> Any:
    """Numpy scalars to Python ones, recursively, before anything is serialised.

    `np.bool_` and `np.int64` do not serialise to JSON, and these values reach
    the append-only ledger, where a half-written line is not an option.
    """
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


@dataclass
class GateResult:
    test: str
    passed: bool
    detail: str

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)


@dataclass
class LabResult:
    verdict: str  # reject | inconclusive | untrustworthy
    gate_passed: bool
    gates: list[GateResult]
    stats: dict[str, Any]
    counts: dict[str, Any]
    caveats: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.gate_passed = bool(self.gate_passed)
        self.stats = plain(self.stats)
        self.counts = plain(self.counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "gate": "PASS" if self.gate_passed else "FAIL",
            "gates": [asdict(g) for g in self.gates],
            "stats": self.stats,
            "counts": self.counts,
        }


def _date_series(frame: pd.DataFrame, column: str = "net") -> pd.Series:
    return frame.groupby("entry_date")[column].mean().sort_index()


def _hac(x: np.ndarray, horizon: int) -> dict[str, float]:
    """Newey-West t on the mean, one-sided, lag at least the holding period.

    `newey_west_variance` already returns the variance OF THE MEAN; dividing
    by n again is the bug that once produced p=0.0000 on noise.
    """
    rule = int(math.floor(4.0 * (x.size / 100.0) ** (2.0 / 9.0)))
    variance, lags = newey_west_variance(x, lags=max(rule, horizon))
    se = math.sqrt(max(variance, 1e-18))
    t = float(x.mean() / se)
    return {"t": t, "se": se, "lags": int(lags), "p_one_sided": 1.0 - normal_cdf(t)}


def _bootstrap(x: np.ndarray, horizon: int, resamples: int, seed: int) -> dict[str, Any]:
    """Stationary block bootstrap over signal dates (the date clusters)."""
    block = max(horizon, optimal_block_length(x))
    result = bootstrap_statistic(
        x, mean_statistic, method="stationary", block_length=block,
        n_resamples=resamples, interval="percentile", seed=seed,
    )
    point = result.point_estimate
    draws = result.distribution
    # One-sided p under H0: mean <= 0, from the bootstrap distribution
    # re-centred on zero.
    p = float((1 + np.sum(draws - point >= point)) / (1 + draws.size))
    return {"ci95": [result.lower, result.upper], "block": int(block),
            "p_one_sided": p, "resamples": int(draws.size)}


def _placebo(spec: SignalSpec, panel: Panel, trades: pd.DataFrame,
             eligible: np.ndarray, observed: float) -> dict[str, Any]:
    """Random names from the same eligible universe, same sessions, same costs.

    Each trade keeps its entry and exit dates and gets a random symbol that
    passed the same raw floors on the same signal date. That holds market
    exposure, timing and trade count fixed, so what remains is whether the
    signal chose better than chance -- skill rather than mechanics.
    """
    horizon = spec.trade.horizon_sessions
    cost = spec.costs.round_trip_bps / 1e4
    pools: dict[int, np.ndarray] = {}
    for s in trades["signal_idx"].unique():
        s = int(s)
        cols = np.flatnonzero(eligible[s])
        entry, exit_ = s + 1, s + horizon
        returns, _ = _window_returns(panel, cols, entry, exit_)
        bench = panel.bench_close[exit_] / panel.bench_open[entry] - 1.0
        excess = returns - bench - cost
        pools[s] = excess[np.isfinite(excess)]

    sizes = np.array([pools[int(s)].size for s in trades["signal_idx"]])
    if np.any(sizes == 0):
        return {"assessed": False, "reason": "a signal date had no eligible placebo names"}
    flat = np.concatenate([pools[int(s)] for s in trades["signal_idx"]])
    # Offsets of each trade's own pool inside `flat`.
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    # The placebo statistic is built exactly like the observed one: mean per
    # entry date, then the mean of those.
    codes, groups = np.unique(trades["entry_date"].to_numpy(), return_inverse=True)
    per_date = np.bincount(groups)
    rng = np.random.default_rng(spec.tests.seed + 1)
    draws = spec.tests.permutation_draws
    null = np.empty(draws)
    for d in range(draws):
        pick = offsets + (rng.random(sizes.size) * sizes).astype(int)
        null[d] = float((np.bincount(groups, weights=flat[pick]) / per_date).mean())
    p = float((1 + np.sum(null >= observed)) / (1 + draws))
    return {
        "assessed": True,
        "draws": draws,
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "percentile_of_observed": float(np.mean(null < observed)),
        "p_one_sided": p,
        "median_pool_size": int(np.median(sizes)),
        "dates": int(codes.size),
    }


def _walk_forward(spec: SignalSpec, trades: pd.DataFrame) -> dict[str, Any]:
    """Out-of-time stability, with purging measured in sessions.

    The rule has no fitted parameter, so nothing is learned on the training
    span; what this measures is whether the effect holds fold after fold. The
    purge still matters -- and `times=` is what makes it a purge in sessions
    rather than in rows -- because a later spec with a fitted threshold will
    reuse this path, and on a panel with many trades per date a row-based gap
    silently does nothing.
    """
    horizon = spec.trade.horizon_sessions
    folds = spec.tests.walk_forward_folds
    times = trades["entry_date"].to_numpy()
    n_dates = int(pd.unique(times).size)
    splits = walk_forward_splits(
        len(trades), times=times, n_folds=folds, label_span=horizon,
        embargo=horizon, min_train=max(2, n_dates // (folds + 1)),
    )
    out = []
    for _train, test in splits:
        fold = trades.iloc[test]
        series = _date_series(fold)
        out.append({
            "start": str(series.index.min().date()),
            "end": str(series.index.max().date()),
            "dates": int(series.size),
            "mean_net_bps": float(series.mean() * 1e4),
        })
    positive = sum(1 for f in out if f["mean_net_bps"] > 0)
    return {
        "folds": out,
        "assessed": bool(out),
        "positive_share": positive / len(out) if out else 0.0,
    }


def _multiple_testing(p: float, prior_p_values: list[float],
                      unknown_prior_trials: int) -> dict[str, Any]:
    """Holm across every trial so far, chosen in advance (promotion => Holm).

    Trials recorded without a machine-readable p-value enter as p = 1.0. That
    is conservative, not neutral: it makes this result's Holm-adjusted p equal
    m * p when it is the smallest, which is an upper bound on its true Holm
    value whatever the missing p-values were.
    """
    values = [*prior_p_values, *([1.0] * unknown_prior_trials), p]
    result = holm(values, alpha=1.0)
    return {
        "method": "holm",
        "trials": len(values),
        "known_prior_p_values": len(prior_p_values),
        "prior_trials_without_p": unknown_prior_trials,
        "adjusted_p": float(result.adjusted[-1]),
    }


def _deflated_sharpe(series: pd.Series, trials: int) -> dict[str, Any]:
    x = series.to_numpy()
    span_days = (series.index.max() - series.index.min()).days
    if x.size < 20 or span_days <= 0 or x.std(ddof=1) <= 0:
        return {"assessed": False}
    per_year = x.size / (span_days / 365.25)
    sharpe = float(x.mean() / x.std(ddof=1) * math.sqrt(per_year))
    probability = deflated_sharpe_ratio(
        sharpe, pd.Series(x), trials, periods_per_year=max(1, round(per_year))
    )
    return {"assessed": probability is not None, "annualised_sharpe": sharpe,
            "observations_per_year": per_year, "probability": probability,
            "trials": trials}


def evaluate(spec: SignalSpec, panel: Panel, trades: Trades, eligible: np.ndarray,
             *, prior_p_values: list[float], unknown_prior_trials: int) -> LabResult:
    th = spec.thresholds
    horizon = spec.trade.horizon_sessions
    frame = trades.frame
    counts: dict[str, Any] = {
        "trades": len(frame),
        "signal_dates": int(frame["entry_date"].nunique()) if not frame.empty else 0,
        "symbols": int(frame["symbol"].nunique()) if not frame.empty else 0,
        "exited_early_last_print": trades.exited_early,
        "dropped": {k: v for k, v in sorted(trades.dropped.items()) if v},
        "panel_symbols": len(panel.symbols),
        "panel_skipped": panel.skipped,
    }
    caveats = [
        "Price-derived history only as far as the bar store is complete; names "
        "missing from the store are missing from the test.",
        "A pass is evidence for human review, never adoption.",
    ]

    if not frame.empty and float(frame["gross"].max()) > SPLIT_BUG_CANARY:
        worst = frame.nlargest(3, "gross")[["symbol", "entry_date", "gross"]]
        detail = "; ".join(
            f"{r.symbol} {r.entry_date.date()} {r.gross:+.0%}" for r in worst.itertuples()
        )
        return LabResult(
            verdict="untrustworthy", gate_passed=False,
            gates=[GateResult("data_integrity", False,
                              f"gross return above {SPLIT_BUG_CANARY:.0%} in one "
                              f"hold, likely an adjustment fault: {detail}")],
            stats={}, counts=counts,
            caveats=[*caveats, "Untrustworthy: investigate the canary before any rerun."],
        )

    enough = (counts["trades"] >= th.min_events
              and counts["signal_dates"] >= th.min_signal_dates)
    if not enough:
        reason = (f"{counts['trades']} trades on {counts['signal_dates']} dates; the "
                  f"spec requires {th.min_events} and {th.min_signal_dates}")
        gates = [GateResult(name, False, f"not assessed: {reason}") for name in (
            "1_better_than_the_alternative", "2_capturable", "3_skill_not_mechanics",
            "4_survives_costs", "5_predicted_in_advance")]
        return LabResult(verdict="inconclusive", gate_passed=False, gates=gates,
                         stats={}, counts=counts,
                         caveats=[*caveats, f"Insufficient sample: {reason}."])

    series = _date_series(frame)
    stress_series = _date_series(frame, "net_stress")
    x = series.to_numpy()
    observed = float(x.mean())

    hac = _hac(x, horizon)
    boot = _bootstrap(x, horizon, spec.tests.bootstrap_resamples, spec.tests.seed)
    placebo = _placebo(spec, panel, frame, eligible, observed)
    walk = _walk_forward(spec, frame)
    mt = _multiple_testing(hac["p_one_sided"], prior_p_values, unknown_prior_trials)
    dsr = _deflated_sharpe(series, mt["trials"])

    half = series.size // 2
    halves = [float(series.iloc[:half].mean()), float(series.iloc[half:].mean())]
    contributions = frame["net"].sort_values(ascending=False)
    total = float(frame["net"].sum())
    top5_share = float(contributions.head(5).sum() / total) if total > 0 else None

    stats = {
        "primary": "mean over signal dates of the mean net excess return vs "
                   f"{spec.benchmark} per date, entry next open, {horizon}-session hold",
        "mean_net_bps": observed * 1e4,
        "mean_net_stress_bps": float(stress_series.mean() * 1e4),
        "mean_gross_excess_bps": float(_date_series(frame, "excess").mean() * 1e4),
        "trade_mean_net_bps": float(frame["net"].mean() * 1e4),
        "hit_rate_net": float((frame["net"] > 0).mean()),
        "effective_sample_size": float(effective_sample_size(x)),
        "hac": hac,
        "bootstrap": {**boot, "ci95_bps": [v * 1e4 for v in boot["ci95"]]},
        "placebo": placebo,
        "walk_forward": walk,
        "halves_mean_net_bps": [v * 1e4 for v in halves],
        "multiple_testing": mt,
        "deflated_sharpe": dsr,
        "top5_trades_share_of_total_net": top5_share,
        "primary_p_one_sided": hac["p_one_sided"],
    }

    gates = [
        GateResult(
            "1_better_than_the_alternative",
            boot["ci95"][0] > 0,
            f"net excess vs {spec.benchmark} {observed * 1e4:+.1f}bps per date, "
            f"95% CI [{boot['ci95'][0] * 1e4:+.1f}, {boot['ci95'][1] * 1e4:+.1f}] "
            f"(block {boot['block']} dates)",
        ),
        GateResult(
            "2_capturable",
            spec.trade.side == "long" and spec.universe.min_price > 0
            and spec.universe.min_median_dollar_volume > 0,
            "long-only, entered at the next open, behind raw price and dollar-volume "
            "floors; measured against a holdable benchmark",
        ),
        GateResult(
            "3_skill_not_mechanics",
            bool(placebo.get("assessed"))
            and placebo["percentile_of_observed"] >= th.placebo_percentile,
            (f"beat {placebo['percentile_of_observed']:.1%} of {placebo['draws']} "
             f"random-name placebos (need {th.placebo_percentile:.0%})")
            if placebo.get("assessed") else f"not assessed: {placebo.get('reason')}",
        ),
        GateResult(
            "4_survives_costs",
            observed * 1e4 >= th.min_net_edge_bps and stress_series.mean() > 0,
            f"{observed * 1e4:+.1f}bps after {spec.costs.round_trip_bps:g}bps "
            f"(need >= {th.min_net_edge_bps:g}); {stress_series.mean() * 1e4:+.1f}bps "
            f"after the {spec.costs.stress_round_trip_bps:g}bps stress cost (need > 0)",
        ),
        GateResult(
            "5_predicted_in_advance",
            mt["adjusted_p"] <= th.alpha and all(h > 0 for h in halves)
            and walk["assessed"]
            and walk["positive_share"] >= th.min_positive_fold_share,
            f"spec hash locked before the run; Holm-adjusted p {mt['adjusted_p']:.4f} "
            f"over {mt['trials']} trials (need <= {th.alpha:g}); halves "
            f"{halves[0] * 1e4:+.1f} / {halves[1] * 1e4:+.1f}bps; "
            f"{walk['positive_share']:.0%} of walk-forward folds positive "
            f"(need {th.min_positive_fold_share:.0%})",
        ),
    ]
    passed = all(g.passed for g in gates)
    if top5_share is not None and top5_share > 0.5:
        caveats.append(f"Concentrated: the top 5 trades are {top5_share:.0%} of total net.")
    if trades.exited_early:
        caveats.append(f"{trades.exited_early} trades closed at their last print "
                       "before the planned exit (delisting or halt), kept, not dropped.")
    return LabResult(
        verdict="inconclusive" if passed else "reject",
        gate_passed=passed, gates=gates, stats=stats, counts=counts, caveats=caveats,
    )
