"""Backfill the hypothesis registry from research already done.

The registry only means something if it knows what has already been tried. These
four were tested before pre-registration existed, so their criteria are
reconstructed from what the ledger recorded rather than written in advance --
which is exactly the weakness pre-registration removes, and is noted on each.

Run once. It refuses duplicates, so re-running is safe.
"""

from __future__ import annotations

from pathlib import Path

from jarvis.research.hypothesis_registry import (
    Hypothesis,
    HypothesisRegistry,
    HypothesisStatus,
    RegistryError,
)

REGISTRY_PATH = Path("hypothesis_registry.jsonl")

PRIOR_WORK = [
    {
        "statement": (
            "Cross-sectional momentum over 20 sessions produces net alpha "
            "against SPY in a long-only book."
        ),
        "prediction": (
            "Reconstructed after the fact: top-decile momentum beats SPY net "
            "of costs with a bootstrap interval excluding zero."
        ),
        "feature_family": "price_momentum",
        "universe": "us_liquid_262",
        "horizon": "20d",
        "success_criteria": {
            "deflated_sharpe_min": 0.95,
            "note": "reconstructed, not pre-registered",
        },
        "status": HypothesisStatus.TESTED_REJECTED,
        "result": {
            "sharpe": 0.92,
            "deflated_sharpe": 0.941,
            "risk_of_ruin": 0.579,
            "p5_drawdown": -0.696,
        },
        "conclusion": (
            "Headline return beat the benchmark but the deflated Sharpe fell "
            "below threshold as trials accumulated, and the drawdown "
            "distribution was unacceptable."
        ),
        "rules_out": [
            "Unconditional cross-sectional momentum on a mid-cap universe does "
            "not survive multiple-testing correction.",
        ],
    },
    {
        "statement": (
            "A classifier on price, volume and volatility features ranks US "
            "equities well enough to beat SPY over 20 sessions."
        ),
        "prediction": (
            "Reconstructed: top-decile by model score beats SPY net of costs "
            "with an interval excluding zero."
        ),
        "feature_family": "price_derived_ml",
        "universe": "us_liquid_262",
        "horizon": "20d",
        "success_criteria": {
            "net_excess_ci_excludes_zero": True,
            "note": "reconstructed, not pre-registered",
        },
        "status": HypothesisStatus.TESTED_REJECTED,
        "result": {
            "auc": 0.560,
            "net_excess_vs_spy_pct": 0.58,
            "net_excess_ci": [-0.57, 1.74],
            "p_value": 0.218,
            "conformal_abstention_at_90": 0.865,
            "effective_n": 1814,
        },
        "conclusion": (
            "Real ranking ability inside the universe and no advantage over the "
            "benchmark. Abstains on 86.5% of rows at 90% coverage."
        ),
        "rules_out": [
            "An AUC near 0.56 on a cross-section is not sufficient to beat a "
            "cap-weighted benchmark from an equal-weight long-only book.",
            "Price-derived features collapse into proxies for realised "
            "volatility; range_20d dominated importance six to one.",
        ],
    },
    {
        "statement": (
            "Point-in-time fundamental features rank US equities well enough to "
            "beat SPY over one month."
        ),
        "prediction": (
            "Reconstructed: top-quintile by model score beats SPY net of costs "
            "with an interval excluding zero."
        ),
        "feature_family": "fundamentals",
        "universe": "operating_companies_162",
        "horizon": "21d",
        "success_criteria": {
            "net_excess_ci_excludes_zero": True,
            "note": "reconstructed, not pre-registered",
        },
        "status": HypothesisStatus.TESTED_REJECTED,
        "result": {
            "auc": 0.550,
            "net_excess_vs_spy_pct": -0.0386,
            "net_excess_ci": [-0.6767, 0.5888],
            "p_value": 0.9046,
            "conformal_abstention_at_90": 0.849,
            "top_feature": "reporting_lag_days",
        },
        "conclusion": (
            "Point estimate slightly negative. Beats the equal-weight universe "
            "but not the index. The strongest features were filing metadata "
            "rather than accounting ratios."
        ),
        "rules_out": [
            "Only 44.4% of a mid-cap universe beats SPY over a month, so an "
            "equal-weight long-only book starts ~5.6 points behind before doing "
            "anything. This is structural, not a feature problem.",
            "Valuation ratios carried almost no weight; whatever weak signal "
            "exists is in how a company files rather than what it reports.",
        ],
    },
    {
        "statement": (
            "Mechanically defined price-action patterns -- fair value gaps, "
            "order blocks, liquidity sweeps, breaks of structure -- carry a "
            "tradeable edge over three sessions."
        ),
        "prediction": (
            "Reconstructed: pattern setups beat SPY net of costs with intervals "
            "excluding zero on the positive side."
        ),
        "feature_family": "price_action_patterns",
        "universe": "us_liquid_250",
        "horizon": "3d",
        "success_criteria": {
            "net_excess_ci_excludes_zero_positive": True,
            "note": "reconstructed, not pre-registered",
        },
        "status": HypothesisStatus.TESTED_REJECTED,
        "result": {
            "setups": 126173,
            "raw_edge_before_costs_pct": 0.0147,
            "cost_round_trip_pct": 0.10,
            "net_excess_vs_spy_pct": -0.2714,
            "net_excess_ci": [-0.3912, -0.1557],
            "hac_t": -5.89,
            "patterns_significantly_negative": 7,
            "patterns_tested": 8,
        },
        "conclusion": (
            "Reliably negative rather than merely useless. Seven of eight "
            "patterns have intervals excluding zero on the negative side. The "
            "model made selection worse, not better."
        ),
        "rules_out": [
            "Textbook price-action patterns on daily bars are negative net of "
            "costs over three sessions. A gross edge of 1.5bps cannot pay a "
            "10bps round trip.",
            "Shorter holds multiply the cost hurdle: a 3-day hold must clear "
            "3.3bps a day against 0.5bps for a 20-day hold.",
        ],
    },
]


def main() -> int:
    registry = HypothesisRegistry(REGISTRY_PATH)
    added = skipped = 0

    for record in PRIOR_WORK:
        hypothesis = Hypothesis(
            statement=record["statement"],
            prediction=record["prediction"],
            feature_family=record["feature_family"],
            universe=record["universe"],
            horizon=record["horizon"],
            success_criteria=record["success_criteria"],
        )
        try:
            registered = registry.register(hypothesis)
        except RegistryError:
            skipped += 1
            continue
        registry.record_result(
            registered.hypothesis_id,
            record["status"],
            record["result"],
            record["conclusion"],
            record["rules_out"],
        )
        added += 1

    print(f"backfilled {added}, already present {skipped}\n")
    print(registry.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
