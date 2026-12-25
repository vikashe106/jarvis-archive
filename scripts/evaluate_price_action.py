"""Do the chart patterns predict anything over a few days, after costs?

Built for the horizon actually being traded: enter on the session after a
pattern completes, hold a small number of days, exit at the close. Holding
overnight is deliberate and structural -- a same-day round trip is a day trade,
and PDT caps those at three per five business days below $25k. An overnight hold
is not a day trade and the rule never applies.

The same gauntlet as every other feature family: purged time-aware walk-forward,
models against a majority baseline, conformal abstention, and net expectancy
after costs. A new idea gets no easier a test than the ones already rejected.

Two things specific to this panel.

**Signals are sampled, not taken daily.** A pattern that fires on consecutive
days is one situation, not several, and counting it as several inflates the
sample. Only rows where a pattern actually fired are kept.

**Costs are charged per round trip on a short hold.** A three-day hold paying
10bps round trip needs to clear 3.3bps a day just to break even, which is a much
harder bar than a twenty-day hold faces. That is the honest arithmetic of
trading more often.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.research.models import (
    build_labels,
    compare_models,
    default_candidates,
    evaluate_model,
)
from jarvis.research.price_action import PRICE_ACTION_FEATURES, add_price_action_features
from jarvis.statistics.bootstrap import bootstrap_statistic
from jarvis.statistics.conformal import ClassificationConformal
from jarvis.statistics.significance import effective_sample_size, mean_significance
from jarvis.storage.bars import BarRepository

BENCHMARK = "SPY"
MIN_PRICE = 3.0
MIN_DOLLAR_VOLUME = 2_000_000.0
MIN_ROWS = 400
ONE_WAY_COST_BPS = 5.0

# Rows are kept only where one of these fired. Everything else is a day with no
# setup, and including those would measure the market rather than the pattern.
TRIGGER_COLUMNS = (
    "fvg_bullish",
    "fvg_bearish",
    "bos_up",
    "bos_down",
    "sweep_high",
    "sweep_low",
    "order_block_bullish",
    "order_block_bearish",
)


def build_panel(
    bars: BarRepository, start: dt.date, end: dt.date, horizon: int, max_symbols: int
) -> pd.DataFrame:
    benchmark = bars.read(BENCHMARK, adjustment="split")
    benchmark = benchmark[(benchmark["date"] >= start) & (benchmark["date"] <= end)]
    bench_close = benchmark["adj_close"].astype("float64")
    bench = pd.DataFrame(
        {
            "date": benchmark["date"].to_numpy(),
            "bench_forward": (
                bench_close.shift(-horizon) / bench_close - 1.0
            ).to_numpy(),
        }
    )

    frames: list[pd.DataFrame] = []
    kept = 0
    for symbol in bars.symbols():
        if symbol == BENCHMARK or kept >= max_symbols:
            continue
        frame = bars.read(symbol, adjustment="split")
        frame = frame[(frame["date"] >= start) & (frame["date"] <= end)]
        if len(frame) < MIN_ROWS:
            continue
        frame = frame.reset_index(drop=True)

        close = frame["adj_close"].astype("float64")
        raw_close = frame["close"].astype("float64")
        volume = frame["volume"].astype("float64")

        # Every price column must be scaled by the SAME close-derived factor.
        # Mixing a raw open with an adjusted close makes every split look like a
        # 10x move: an earlier version of this script did exactly that and
        # reported a raw edge of +5,689,428,100% per setup with an AUC of 0.674,
        # which was the model learning split dates rather than patterns. The
        # backtester hit the identical bug once already.
        factor = (close / raw_close).where(raw_close > 0, 1.0)
        adjusted = frame.copy()
        for column in ("open", "high", "low"):
            adjusted[column] = frame[column].astype("float64") * factor
        adjusted["close"] = close
        open_ = adjusted["open"]

        features = add_price_action_features(adjusted)
        rows = features.copy()
        rows["date"] = frame["date"].to_numpy()
        rows["symbol"] = symbol

        # Entry is the NEXT session's open; the signal is only known at today's
        # close, so filling at today's close would be trading on information
        # that arrived after the fill.
        entry = open_.shift(-1)
        exit_price = close.shift(-horizon)
        rows["forward"] = (exit_price / entry - 1.0).to_numpy()

        # Tradability filters must use the price actually paid at the time, not
        # the split-adjusted one. AITX traded at $0.0047 in 2017 and its
        # adjusted price is $470,000 because of later reverse splits, so it
        # passed a "price >= $3" filter while being a sub-penny OTC stock. Its
        # genuine +784% three-day pump then looked like a data fault. Both the
        # price floor and the dollar-volume floor are about what could really be
        # traded, so both use raw prices.
        rows["_price"] = raw_close.to_numpy()
        rows["_dollar_volume"] = (raw_close * volume).rolling(20).median().to_numpy()

        rows = rows[
            (rows["_price"] >= MIN_PRICE)
            & (rows["_dollar_volume"] >= MIN_DOLLAR_VOLUME)
        ]
        triggered = rows[list(TRIGGER_COLUMNS)].sum(axis=1) > 0
        rows = rows[triggered].dropna(subset=["forward"])
        if rows.empty:
            continue
        frames.append(rows)
        kept += 1

    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.merge(bench, on="date", how="inner").dropna(subset=["bench_forward"])
    return panel.sort_values(["date", "symbol"]).reset_index(drop=True)


def report_series(name: str, values: np.ndarray, periods_per_year: float) -> str:
    if values.size < 20:
        return f"{name}: only {values.size} observations, not assessed"
    mean = float(np.mean(values))
    boot = bootstrap_statistic(
        values, np.mean, method="moving_block", confidence=0.95,
        interval="bca", seed=42,
    )
    significance = mean_significance(values)
    try:
        annual = (1 + mean) ** periods_per_year - 1 if mean > -1 else float("nan")
    except OverflowError:
        # Reached only on data already wrong by orders of magnitude.
        annual = float("inf")
    # An interval entirely below zero excludes it just as much as one above.
    # Testing only the lower bound labelled a significantly NEGATIVE result
    # "spans zero", which reads as "no effect" when the finding is that the
    # effect is real and costs money.
    if boot.lower > 0:
        verdict = "excludes zero (positive)"
    elif boot.upper < 0:
        verdict = "excludes zero (NEGATIVE)"
    else:
        verdict = "spans zero"
    return (
        f"{name}\n"
        f"  mean per trade    {mean:+.4%}  (annualised ~{annual:+.1%})\n"
        f"  95% block CI      [{boot.lower:+.4%}, {boot.upper:+.4%}]  {verdict}\n"
        f"  HAC t-statistic   {significance.t_statistic:+.2f}  p={significance.p_value:.4f}\n"
        f"  observations      {values.size} raw, "
        f"{effective_sample_size(values):.0f} effective\n"
        f"  hit rate          {float(np.mean(values > 0)):.1%}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=3, help="sessions held")
    parser.add_argument("--symbols", type=int, default=1200)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=250)
    parser.add_argument("--start", default="2014-01-02")
    parser.add_argument("--model", default="random forest")
    args = parser.parse_args()

    bars = BarRepository(Path("data/historical"))
    print(f"building panel, {args.horizon}-session hold...", flush=True)
    panel = build_panel(
        bars,
        dt.date.fromisoformat(args.start),
        dt.date(2026, 8, 31),
        args.horizon,
        args.symbols,
    )
    if panel.empty:
        print("no rows")
        return 1

    y = build_labels(panel["forward"].to_numpy(), panel["bench_forward"].to_numpy())
    X = panel[list(PRICE_ACTION_FEATURES)].copy()
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    times = panel["date"].to_numpy()

    # A forward return this large is not a trade, it is a corrupted price
    # series. Refusing here rather than modelling it is the difference between
    # catching the bug and publishing it.
    extreme = panel["forward"].abs() > 5.0
    if extreme.any():
        worst = panel.loc[panel["forward"].abs().idxmax()]
        print(
            f"REFUSING: {int(extreme.sum())} setups have |forward return| > 500%. "
            f"Worst is {worst['symbol']} on {worst['date']} at "
            f"{worst['forward']:+.1%}."
        )
        print(
            "  Either the price series is mis-adjusted or the universe "
            "contains something untradeable. A model trained on sub-penny "
            "pumps looks excellent and cannot be traded, so this stops rather "
            "than modelling it."
        )
        return 1

    cost = 2 * ONE_WAY_COST_BPS / 10_000.0
    print(f"panel        {len(X):,} setups x {X.shape[1]} features")
    print(f"symbols      {panel['symbol'].nunique():,}")
    print(f"dates        {panel['date'].min()} .. {panel['date'].max()}")
    print(f"base rate    {y.mean():.1%} beat SPY over {args.horizon} sessions")
    print(f"raw edge     {panel['forward'].mean():+.4%} per setup before costs")
    print(f"cost         {cost:.4%} round trip, so the bar is {cost:.4%}")
    print()

    comparison = compare_models(
        X, y, times=times, n_folds=args.folds,
        label_span=args.horizon, embargo=2, min_train=args.min_train,
    )
    print(comparison.render())

    print()
    print("=" * 72)
    print("ECONOMICS")
    print("=" * 72)
    evaluation = evaluate_model(
        args.model, default_candidates()[args.model], X, y, times=times,
        n_folds=args.folds, label_span=args.horizon, embargo=2,
        min_train=args.min_train, compute_importance=False,
    )
    if evaluation.oos_index.size == 0:
        print("no out-of-sample predictions")
        return 1

    rows = panel.iloc[evaluation.oos_index].copy()
    rows["score"] = evaluation.oos_predictions
    taken = rows[rows["score"] >= rows["score"].quantile(0.80)]

    net = taken["forward"].to_numpy() - cost
    excess = net - taken["bench_forward"].to_numpy()
    periods = 252 / max(args.horizon, 1)
    print(f"top-quintile setups taken: {len(taken):,}")
    print()
    print(report_series("NET RETURN per trade", net, periods))
    print()
    print(report_series("NET EXCESS vs SPY  <- the claim", excess, periods))

    order = np.argsort(evaluation.oos_index)
    probabilities = evaluation.oos_predictions[order]
    actuals = evaluation.oos_actuals[order]
    half = probabilities.size // 2
    print()
    print("CONFORMAL ABSTENTION")
    for level in (0.10, 0.20):
        conformal = ClassificationConformal(alpha=level).calibrate(
            probabilities[:half], actuals[:half]
        )
        sets = conformal.predict_sets(probabilities[half:])
        summary = conformal.summarise(sets)
        print(
            f"  at {1 - level:.0%} coverage: decisive on "
            f"{summary['decisive_rate']:.1%}, abstains on "
            f"{summary['abstention_rate']:.1%}"
        )

    print()
    print("PER-PATTERN RAW EDGE (net of costs, before any model)")
    print("-" * 72)
    for column in TRIGGER_COLUMNS:
        fired = panel[panel[column] > 0]
        if len(fired) < 100:
            print(f"  {column:<24} only {len(fired)} occurrences, not assessed")
            continue
        values = fired["forward"].to_numpy() - cost - fired["bench_forward"].to_numpy()
        boot = bootstrap_statistic(
            values, np.mean, method="moving_block", confidence=0.95,
            interval="bca", seed=42,
        )
        flag = "  <- excludes zero" if boot.lower > 0 or boot.upper < 0 else ""
        print(
            f"  {column:<24} {len(fired):>7,} setups  "
            f"{values.mean():+.4%}  CI [{boot.lower:+.4%}, {boot.upper:+.4%}]{flag}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
