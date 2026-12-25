"""Pre-register the index-timing hypotheses, before any of them is run.

Three published rules, not three rules I invented after looking. That
distinction is the point: each has a citation, a parameter fixed by its author
rather than by me, and a prediction written here before the first backtest.

The success criteria are deliberately hard and are set against the ladder rather
than against zero. A timing rule that returns less than SPY but with a much
smaller drawdown is a real result for an account that cannot hedge; a rule that
merely beats cash has demonstrated that stocks go up.

Registering these raises the multiple-testing bar for everything that follows --
`HypothesisRegistry.required_evidence` widens the Bonferroni correction and the
deflated-Sharpe floor with every trial. That is the intended cost of looking.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.research.hypothesis_registry import (
    Hypothesis,
    HypothesisRegistry,
)

REGISTRY = Path("hypothesis_registry.jsonl")

UNIVERSE = "SPY, QQQ, IWM and defensive legs (TLT, IEF, SHY, GLD), 1993-2026"
HORIZON = "monthly decision, holds of one month to several years"

CRITERIA = {
    "beats_spy_annualised": 0.0,
    "or_matches_spy_with_lower_drawdown": True,
    "max_drawdown_improvement_required_if_return_lower": 0.20,
    "costs": "21.6bps round trip charged on turnover",
    "placebo": "block-permutation on shuffled returns, actual must exceed the 95th percentile",
    "split_half": "sign must agree in both halves",
    "significance": "Bonferroni-corrected for every trial in the registry",
}

HYPOTHESES = [
    Hypothesis(
        statement=(
            "A 200-day moving-average filter on SPY (Faber 2007) improves "
            "risk-adjusted return against buy-and-hold: hold SPY while its close "
            "is above its 200-day average, hold the cash proxy otherwise."
        ),
        prediction=(
            "It will NOT beat SPY on total return over 1993-2026, because the "
            "sample is dominated by bull markets and the rule pays a premium "
            "every time it exits and re-enters a shallow dip. It WILL reduce "
            "maximum drawdown by at least a fifth, because it exits early in "
            "both 2000-2002 and 2007-2009. Judged on drawdown, not return."
        ),
        feature_family="index_timing_sma200",
        universe=UNIVERSE,
        horizon=HORIZON,
        success_criteria=CRITERIA,
    ),
    Hypothesis(
        statement=(
            "Absolute time-series momentum (Moskowitz, Ooi and Pedersen 2012) "
            "improves risk-adjusted return: hold SPY when its trailing twelve-"
            "month return is positive, hold the cash proxy otherwise."
        ),
        prediction=(
            "Same shape as the moving-average rule and for the same reason -- "
            "both are trend filters and they will agree most of the time. It "
            "will trade less often than the 200-day rule, so its cost drag will "
            "be smaller, and its drawdown reduction will be similar or slightly "
            "worse because a twelve-month lookback exits later."
        ),
        feature_family="index_timing_absolute_momentum_12m",
        universe=UNIVERSE,
        horizon=HORIZON,
        success_criteria=CRITERIA,
    ),
    Hypothesis(
        statement=(
            "Dual momentum (Antonacci 2014) beats SPY on total return: hold "
            "whichever of SPY or QQQ has the higher trailing twelve-month "
            "return, but only while that return is positive, otherwise hold the "
            "defensive leg."
        ),
        prediction=(
            "This is the only one of the three with a plausible route to "
            "beating SPY on return, because the relative leg can capture the "
            "mega-cap concentration that made QQQ outperform by 4.8%/yr over "
            "2015-2026. That is also the reason to distrust it: the relative "
            "leg is a bet on the last decade's dominant trade. Expect it to "
            "beat SPY in-sample and to fail the split-half test, with the "
            "advantage concentrated in the second half."
        ),
        feature_family="index_timing_dual_momentum",
        universe=UNIVERSE,
        horizon=HORIZON,
        success_criteria=CRITERIA,
    ),
]


def main() -> int:
    registry = HypothesisRegistry(REGISTRY)
    before = registry.trials()

    for hypothesis in HYPOTHESES:
        existing = registry.get(hypothesis.hypothesis_id)
        if existing is not None:
            print(f"  already registered: {existing.hypothesis_id}")
            continue
        saved = registry.register(hypothesis)
        print(f"  registered {saved.hypothesis_id}  {saved.feature_family}")

    bar = registry.required_evidence()
    print(f"\ntrials before this batch: {before}")
    print(f"trials now:               {registry.trials()}")
    print("\nEVIDENCE BAR the results must clear:")
    print(bar.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
