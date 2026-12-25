"""Pre-register the second batch of overlay hypotheses.

Three, not thirty. Every registration raises the bar for everything that
follows -- the Bonferroni alpha tightened from 0.00417 to 0.00333 when the last
batch went in -- so the cost of looking is paid up front and deliberately.

Each has a reason to exist beyond "it might work":

**A defensive leg** extends the one rule that survived. SMA200 holds cash when
it exits, and cash earned 2.5%/yr over the sample. If the exit parked in bonds
instead, the rule might gain a return claim to go with its drawdown claim,
which is the difference between something worth shadowing and something worth
funding.

**Volatility targeting** is a different mechanism, not another trend filter.
Moreira and Muir (2017) scale exposure by the inverse of recent realised
volatility. This account cannot use leverage, so the rule can only ever
de-risk -- which is a weaker version of the published one, and the prediction
says so.

**The election cycle** is the operator's own hypothesis, raised early on: that
the market has historically been weak around midterms. Thirty-three years is
eight congressional cycles, which is a small sample and is the reason to state
in advance what would count as evidence.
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

CRITERIA = {
    "beats_spy_annualised": 0.0,
    "or_matches_spy_with_lower_drawdown": True,
    "max_drawdown_improvement_required_if_return_lower": 0.20,
    "costs": "21.6bps round trip charged on turnover",
    "drawdown_placebo": "block permutation holding exposure fixed, 95th percentile",
    "split_half": "sign must agree in both halves",
    "significance": "Bonferroni-corrected across every trial in the registry",
}

HYPOTHESES = [
    Hypothesis(
        statement=(
            "Parking the SMA200 exit in intermediate treasuries (IEF) rather "
            "than in cash gives the rule a return claim without surrendering "
            "its drawdown claim."
        ),
        prediction=(
            "It will beat the cash version on return, because bonds out-yielded "
            "T-bills over 2002-2026 and because the periods the rule sits out "
            "are equity drawdowns, which is when treasuries rally. The gain "
            "will be smaller than a naive backtest suggests because the sample "
            "starts in 2002 and therefore contains a four-decade bond bull "
            "market that ended in 2022. I expect it to beat SPY on return by a "
            "small margin and to fail the corrected significance bar, and I "
            "expect the drawdown improvement to hold. If it beats SPY by more "
            "than three points a year I will treat that as a warning about the "
            "sample rather than as a discovery."
        ),
        feature_family="overlay_sma200_bond_leg",
        universe="SPY and IEF, 2002-07-26 to 2026-09-04 (IEF inception)",
        horizon="monthly decision",
        success_criteria=CRITERIA,
    ),
    Hypothesis(
        statement=(
            "Volatility targeting improves risk-adjusted return against SPY "
            "buy-and-hold: scale SPY exposure by the ratio of a target "
            "volatility to trailing realised volatility, capped at 1.0 because "
            "this account cannot borrow."
        ),
        prediction=(
            "Sharpe will improve and total return will fall, because the cap "
            "removes the leverage that does the work in the published version "
            "-- without it the rule can only ever hold less than the index, so "
            "it must give up return in exchange for the volatility reduction. "
            "The drawdown improvement should survive the exposure-matched "
            "placebo, because volatility clusters and rises before and during "
            "declines, which is a real timing signal rather than an absence. "
            "It will trade more than SMA200 and cost more."
        ),
        feature_family="overlay_volatility_target",
        universe="SPY, 1993-01-29 to 2026-09-04",
        horizon="monthly decision on a 60-day realised volatility estimate",
        success_criteria=CRITERIA,
    ),
    Hypothesis(
        statement=(
            "The US congressional election cycle predicts index returns: the "
            "twelve months before a midterm election are weaker than the rest "
            "of the cycle, and the twelve months after are stronger."
        ),
        prediction=(
            "The pattern will appear in the point estimates, because it is "
            "widely reported and reported patterns are usually visible in the "
            "sample that produced them. It will not survive the corrected "
            "significance bar: eight cycles is eight effective observations "
            "however many daily bars they contain, and no seasonal claim can "
            "clear p<0.003 on eight events. Recorded so the operator's own "
            "hypothesis gets a real test rather than a shrug."
        ),
        feature_family="overlay_election_cycle",
        universe="SPY, 1993-01-29 to 2026-09-04, eight congressional cycles",
        horizon="calendar, twelve-month windows around November elections",
        success_criteria={**CRITERIA, "effective_sample": "cycles, not days"},
    ),
]


def main() -> int:
    registry = HypothesisRegistry(REGISTRY)
    for hypothesis in HYPOTHESES:
        if registry.get(hypothesis.hypothesis_id) is not None:
            print(f"  already registered: {hypothesis.hypothesis_id}")
            continue
        saved = registry.register(hypothesis)
        print(f"  registered {saved.hypothesis_id}  {saved.feature_family}")

    print(f"\ntrials now {registry.trials()}")
    print(registry.required_evidence().render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
