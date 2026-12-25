"""Do the price features combine into something no single one of them is?

Pre-registered as H-599c0bc032 before anything here was computed.

Every one of the 180 hypotheses tested so far has been univariate, and the
univariate answer is unusually specific. The information coefficients are real
and overwhelmingly significant -- 132 of 174 survive correction on ten years,
with t reaching 6.66 -- and not one of them converts into a decile that clears
21.6bps of cost. The pipeline control says why: it detects a planted edge down
to 19.3bps per five days, and these features live in the band between that and
the cost.

That is precisely the situation where combining might work. Several weak but
genuine signals could add to one that clears the hurdle. This is the test of
that, and it is the last untried idea in the price-derived family.

**The target is a cross-sectional percentile RANK, and it took one wrong turn
to get there.** The first version classified "lands in the top quintile of
excess return on its own date". That is cross-sectional, which fixes the obvious
problem -- a model trained on raw returns learns the market's direction and
ranks nothing -- and it introduces a subtler one that produced an AUC of 0.67
beside a net edge of minus six basis points.

Measured directly: `atr_pct` scores 0.643 predicting the top quintile, 0.680
predicting the BOTTOM quintile, and 0.716 predicting *either tail*. It is not
predicting direction at all. Volatile names populate both tails, so a classifier
handed a tail-membership target learns volatility, scores well, and a long-only
decile built on it buys the most volatile names and receives a mixture of
winners and losers. The trend features run the other way, below 0.5, because
steady names cluster in the middle.

So the target is the percentile rank itself and the model is a regressor. "Will
this name finish high in the cross-section" cannot be answered by predicting
"this name will finish far from the middle", which is exactly the failure above.
The out-of-sample metric is per-date Spearman IC -- the same quantity the 174
univariate hypotheses were judged on, so the comparison is like for like -- and
AUC is not reported at all, because on this problem it measures dispersion.

**Validation is purged, embargoed and TIME-aware.** `walk_forward_splits` is
given the per-row date, so the gap between train and test is measured in
sessions rather than rows. On a panel with three thousand names per date a
row-based gap of thirty covers a hundredth of one session, the purge silently
does nothing, and every score comes back inflated. This project has already
shipped that bug once.

**Nothing is scaled using the future.** Any transform is fitted on the training
fold alone. Fitting a scaler on the whole panel leaks the future into the past
in a way that is invisible in the output and inflates everything.

**The comparison is the best single feature, not the average one.** Beating the
average member of a set is most of what averaging does, and it is not evidence
that combining added anything.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.research.models import walk_forward_splits
from jarvis.research.swing_features import FeatureConfig, feature_columns
from jarvis.statistics.significance import (
    newey_west_variance,
    overlapping_effective_size,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PANEL = REPO / "data/panels/swing_panel_10y.parquet"
ROUND_TRIP = 0.00216
COST_PER_SIDE = 0.001087
FACTORS = REPO / "data/reference/fama_french_daily.parquet"

# Price *levels* are not features: ranking a universe by `ma_50` ranks it by
# share price. Excluded for the same reason as in the univariate study.
LEVELS = {"close", "atr", "dollar_volume"} | {
    f"ma_{w}" for w in FeatureConfig().ma_windows
}


def load(panel_path: Path, horizon: int) -> tuple[pd.DataFrame, list[str], str]:
    label = f"excess_ret_{horizon}d"
    available = set(pq.ParquetFile(panel_path).schema.names)
    features = [c for c in feature_columns() if c not in LEVELS and c in available]
    features += [c for c in ("pct_of_52w_high", "idio_vol_60d") if c in available]

    frame = pd.read_parquet(
        panel_path, columns=["date", "symbol", "close", label, *features]
    )
    frame = frame.dropna(subset=[label])
    frame = frame.sort_values(["date", "symbol"]).reset_index(drop=True)
    return frame, features, label


def cross_sectional_target(frame: pd.DataFrame, label: str) -> np.ndarray:
    """Percentile rank of the excess return within the name's own date, in [0,1].

    Cross-sectional, so the market's direction is removed by construction, and
    directional, unlike tail membership. A model cannot score on this by
    predicting that a name will land far from the middle -- which is what a
    top-quintile classifier rewards, and what `atr_pct` supplies at an AUC of
    0.72 with no edge whatsoever.
    """
    return frame.groupby("date")[label].rank(pct=True).to_numpy().astype("float32")


def mean_ic(frame: pd.DataFrame, scores: np.ndarray, target: np.ndarray) -> float:
    """Mean per-date Spearman IC between a score and the realised rank.

    The same quantity the 174 univariate hypotheses were judged on, so a model
    and a single feature are compared on identical terms.
    """
    work = pd.DataFrame(
        {"date": frame["date"].to_numpy(), "s": scores, "y": target}
    ).dropna()
    values = []
    for _, group in work.groupby("date", sort=False):
        if len(group) < 20 or group["s"].nunique() < 5:
            continue
        rho = stats.spearmanr(group["s"], group["y"]).statistic
        if np.isfinite(rho):
            values.append(rho)
    return float(np.mean(values)) if values else float("nan")


def univariate_baseline(
    frame: pd.DataFrame, features: list[str], y: np.ndarray, test_idx: np.ndarray
) -> tuple[str, float]:
    """The best single feature on the same test rows, by mean IC.

    A deliberately hard bar: the maximum over sixty options (thirty features,
    both signs) chosen ON the test rows, so it is optimistically biased in the
    baseline's favour. Beating the *average* feature is most of what averaging
    does and would be no evidence at all.
    """
    sub = frame.iloc[test_idx]
    target = y[test_idx]
    best_name, best = "", 0.0
    for name in features:
        scores = sub[name].to_numpy()
        for direction in (1.0, -1.0):
            value = mean_ic(sub, direction * scores, target)
            if np.isfinite(value) and value > best:
                best, best_name = value, f"{name}{'' if direction > 0 else ' (inv)'}"
    return best_name, best


def decile_edge(
    frame: pd.DataFrame, scores: np.ndarray, label: str, horizon: int
) -> dict:
    """Top-decile minus universe mean per date, net of the measured round trip."""
    work = frame.assign(_score=scores)
    rows = []
    for _, group in work.groupby("date", sort=True):
        pair = group[["_score", label]].dropna()
        if len(pair) < 50:
            continue
        k = max(len(pair) // 10, 5)
        top = pair.sort_values("_score", ascending=False).head(k)
        rows.append(top[label].mean() - pair[label].mean())
    if len(rows) < 30:
        return {"gross": np.nan, "net": np.nan, "t": np.nan, "p": np.nan, "dates": len(rows)}
    edge = np.asarray(rows, dtype="float64")
    variance, _ = newey_west_variance(edge, lags=horizon)
    se = float(np.sqrt(variance))
    t = float(edge.mean()) / se if se > 0 else float("nan")
    eff = overlapping_effective_size(edge.size, horizon)
    p = 2 * (1 - stats.t.cdf(abs(t), df=max(eff - 1, 1))) if np.isfinite(t) else np.nan
    return {
        "gross": float(edge.mean()),
        "net": float(edge.mean()) - ROUND_TRIP,
        "t": t,
        "p": p,
        "dates": edge.size,
    }


def make_models() -> dict:
    """The models, and why these two.

    `HistGradientBoosting` is the tree model: it captures interactions and
    non-linearity, which is the only mechanism by which a combination could beat
    the best single feature by more than averaging would.

    Logistic regression is not a formality. If a linear combination does as well
    as the tree, the result is simpler, likelier to be real, and far less likely
    to be the model memorising a regime. On a financial panel a tree winning by
    a wide margin is usually a warning rather than a discovery.

    LightGBM is deliberately absent. Version 4.7.0 segfaults against numpy 2.5.2
    in this environment -- an access violation on a trivial 5,000-row synthetic
    fit, reproduced across every label dtype -- so it is an unusable dependency
    here rather than a modelling choice.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "gbm": lambda: HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=200,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        ),
        # The imputer and scaler live inside the pipeline so they are fitted on
        # the training fold alone. Fitting either on the whole panel leaks the
        # future into the past invisibly and inflates every score.
        "linear": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
    }


def portfolio_returns(
    frame: pd.DataFrame, scores: np.ndarray, horizon: int, decile: float = 0.10
) -> tuple[list, np.ndarray]:
    """Daily returns of the model's top decile, one-session lag, cohorts averaged.

    Averaged and never summed: `horizon` overlapping cohorts summed would report
    a `horizon`-times levered book, a mistake this project has already made once
    and measured at a market beta of 2.85.
    """
    work = frame.assign(_score=scores)
    dates = sorted(work["date"].unique())
    prices = work.pivot_table(index="date", columns="symbol", values="close")
    realised = prices / prices.shift(1) - 1.0
    by_date = dict(list(work.groupby("date")))

    holdings: list[tuple[int, pd.Index]] = []
    pending = None
    out_dates, out_returns = [], []

    for date in dates:
        if holdings and date in realised.index:
            today = realised.loc[date]
            per_cohort = [
                float(today.reindex(s).dropna().mean()) for _, s in holdings
            ]
            per_cohort = [r for r in per_cohort if np.isfinite(r)]
            if per_cohort:
                out_dates.append(date)
                out_returns.append(float(np.mean(per_cohort)))

        holdings = [(a + 1, s) for a, s in holdings if a + 1 < horizon]
        if pending is not None and len(pending):
            holdings.append((0, pending))
        pending = None

        group = by_date.get(date)
        if group is None:
            continue
        row = group[["symbol", "_score"]].dropna()
        if len(row) < 50:
            continue
        k = max(int(len(row) * decile), 5)
        pending = pd.Index(
            row.sort_values("_score", ascending=False).head(k)["symbol"]
        )

    returns = np.asarray(out_returns, dtype="float64")
    return out_dates, returns - 2.0 * COST_PER_SIDE / horizon


def attribute_portfolio(frame: pd.DataFrame, scores: np.ndarray, horizon: int) -> None:
    """The decisive pre-registered criterion: alpha with a CI excluding zero.

    Every result in this project that reached this point has died here. A model
    that ranks well and earns a positive net edge has still proved nothing if
    the return is a portfolio of exposures anyone can buy in an index fund.
    """
    from jarvis.research.factor_model import FactorSet, attribute

    factors = pd.read_parquet(FACTORS).set_index("date")
    dates, returns = portfolio_returns(frame, scores, horizon)
    if len(returns) < 60:
        print("  too few days for attribution")
        return
    result = attribute(returns, dates, FactorSet(factors))
    print()
    print("  FACTOR ATTRIBUTION of the model's own top decile")
    print(f"    return   {float(returns.mean()) * 252 * 100:+.2f}%/yr net")
    print(f"    alpha    {result.annualised_alpha * 100:+.2f}%/yr   "
          f"t={result.alpha_t:+.2f}  p={result.alpha_p:.4f}  R2={result.r_squared:.3f}")
    low, high = result.alpha_ci
    print(f"    alpha CI [{low * 100:+.4f}%, {high * 100:+.4f}%] per period"
          f"   {'EXCLUDES zero' if low > 0 or high < 0 else 'spans zero'}")
    loadings = "  ".join(
        f"{k} {v:+.2f}" for k, v in result.betas.items() if abs(v) > 0.05
    )
    print(f"    betas    {loadings}")
    print(f"    {result.verdict()[:160]}")


def run(panel_path: Path, horizon: int, folds: int, sample_dates: int) -> dict:
    frame, features, label = load(panel_path, horizon)
    if sample_dates:
        keep = sorted(frame["date"].unique())[-sample_dates:]
        frame = frame[frame["date"].isin(set(keep))].reset_index(drop=True)

    y = cross_sectional_target(frame, label)
    X = frame[features].to_numpy(dtype="float32")
    dates = frame["date"].to_numpy()

    print(f"\n{'=' * 78}")
    print(f"HORIZON {horizon}d   {len(frame):,} rows, {frame['date'].nunique():,} dates, "
          f"{len(features)} features")
    print("target: percentile rank of excess return within its own date")
    print("=" * 78)

    splits = walk_forward_splits(
        len(frame),
        times=dates,
        n_folds=folds,
        label_span=horizon,
        embargo=max(horizon // 2, 5),
        min_train=400,
    )
    if not splits:
        print("no usable splits")
        return {}
    print(f"{len(splits)} purged folds, gap = {horizon} + {max(horizon // 2, 5)} sessions\n")

    builders = make_models()
    oos = {name: np.full(len(frame), np.nan) for name in builders}
    rows = []
    for i, (train_idx, test_idx) in enumerate(splits, 1):
        base_name, base_auc = univariate_baseline(frame, features, y, test_idx)
        record = {
            "fold": i, "train": len(train_idx), "test": len(test_idx),
            "base_auc": base_auc, "base": base_name,
        }
        for name, build in builders.items():
            began = time.time()
            model = build()
            model.fit(X[train_idx], y[train_idx])
            predicted = model.predict(X[test_idx])
            oos[name][test_idx] = predicted
            record[f"ic_{name}"] = mean_ic(
                frame.iloc[test_idx], predicted, y[test_idx]
            )
            record[f"secs_{name}"] = time.time() - began
        rows.append(record)
        print(f"  fold {i}  train {len(train_idx):>9,}  test {len(test_idx):>8,}  "
              f"gbm IC {record['ic_gbm']:+.4f}  linear {record['ic_linear']:+.4f}  "
              f"best single {base_auc:.4f} ({base_name})")

    folds_frame = pd.DataFrame(rows)
    mean_base = folds_frame["base_auc"].mean()
    aucs = {name: folds_frame[f"ic_{name}"].mean() for name in builders}
    print()
    for name, value in aucs.items():
        print(f"  mean OOS IC {name:<8} {value:+.4f}   vs best single "
              f"{mean_base:+.4f}   {value - mean_base:+.4f}")

    best_model = max(aucs, key=aucs.get)
    mean_auc = aucs[best_model]
    oos_scores = oos[best_model]
    print(f"  carrying {best_model} forward to the portfolio test")

    scored = np.isfinite(oos_scores)
    result = decile_edge(frame[scored], oos_scores[scored], label, horizon)
    print("\n  LONG-ONLY TOP DECILE on out-of-sample scores only")
    print(f"    gross {result['gross'] * 100:+.3f}%   net {result['net'] * 100:+.3f}%"
          f"   t={result['t']:.2f}  p={result['p']:.4f}  over {result['dates']:,} dates")

    if np.isfinite(result["net"]) and result["net"] > 0 and result["p"] < 0.05:
        attribute_portfolio(frame[scored], oos_scores[scored], horizon)
    else:
        print("  net edge is not positive at p<0.05; attribution not reached")

    return {
        "horizon": horizon, "mean_auc": mean_auc, "best_single_auc": mean_base,
        "aucs": aucs, "best_model": best_model,
        "folds": folds_frame, "decile": result,
        "oos_scores": oos_scores, "scored": scored, "frame": frame, "label": label,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(DEFAULT_PANEL))
    parser.add_argument("--horizons", nargs="*", type=int, default=[5, 20])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--sample-dates", type=int, default=0,
                        help="use only the most recent N dates (0 = all)")
    args = parser.parse_args()

    print("MULTIVARIATE PRICE MODEL   (pre-registered H-599c0bc032)")
    print("The last untried idea in the price-derived family. Univariate ICs are")
    print("real and each is worth less than the 21.6bps it costs to act on; this")
    print("asks whether they add to something that clears it.")
    print("A p-value must now clear 0.00455 to be evidence -- eleven trials.")

    results = []
    for horizon in args.horizons:
        out = run(Path(args.panel), horizon, args.folds, args.sample_dates)
        if out:
            results.append(out)

    print(f"\n{'=' * 78}")
    print("SUMMARY")
    print("=" * 78)
    print(f"  {'h':>4}{'model IC':>12}{'best single':>13}{'diff':>9}"
          f"{'net edge':>11}{'p':>9}")
    for r in results:
        d = r["decile"]
        print(f"  {r['horizon']:>4}{r['mean_auc']:>+12.4f}{r['best_single_auc']:>+13.4f}"
              f"{r['mean_auc'] - r['best_single_auc']:>+9.4f}"
              f"{d['net'] * 100:>10.3f}%{d['p']:>9.4f}")

    beat = [r for r in results if r["mean_auc"] > r["best_single_auc"]]
    tradeable = [r for r in results
                 if r["decile"]["net"] > 0 and r["decile"]["p"] < 0.05]
    print()
    print(f"  beat the best single feature: {len(beat)}/{len(results)}")
    print(f"  positive net edge at p<0.05:  {len(tradeable)}/{len(results)}")
    if not tradeable:
        print()
        print("  Rejected. Combining did not produce what the parts lacked, which")
        print("  is the more likely outcome when the parts are individually real")
        print("  and individually too small: adding several signals that each sit")
        print("  below a cost threshold does not reliably clear it, because they")
        print("  are correlated with one another and with the same factor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
