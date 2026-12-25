"""Pre-register the catalyst entry-timing paper experiment, before its first order.

    .\\.venv\\Scripts\\python.exe scripts\\register_catalyst_timing.py            # show, write nothing
    .\\.venv\\Scripts\\python.exe scripts\\register_catalyst_timing.py --write    # register

Design: docs/PAPER_TIMING_EXPERIMENT.md. Rules: jarvis/apex/catalyst_paper.py.
The success criteria below embed every `CatalystPolicy` field, so the
hypothesis fingerprint changes if any rule changes: a changed rule is a new
hypothesis, and the registry refuses to treat it as the old one.

The paper runner (`scripts/run_paper_catalyst.py --execute`) refuses to send an
order without the id this prints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jarvis.apex.catalyst_paper import (  # noqa: E402
    SLOT_SALT,
    STRATEGY_VERSION,
    CatalystPolicy,
)
from jarvis.research.hypothesis_registry import (  # noqa: E402
    Hypothesis,
    HypothesisRegistry,
)

FEATURE_FAMILY = "catalyst_entry_timing"
REGISTRY = REPO / "hypothesis_registry.jsonl"


def hypothesis() -> Hypothesis:
    p = CatalystPolicy()
    return Hypothesis(
        statement=(
            "When catalyst_watch flags a positive high- or medium-materiality event, "
            "entering in the alert's own session earns more, net of costs, than "
            "entering the same name at a random 10-minute slot in the next two "
            "sessions, with the same stop, target, share count and time stop. Share "
            "counts are set by conviction, identically in both sleeves."
        ),
        prediction=(
            "No detectable difference. The alerts reach JARVIS 1-6 hours after "
            "publication for most rows, from free news feeds, so whatever drift "
            "follows the news is likely already priced by the first cycle. Mean "
            "paired difference r_alert - r_control within +/-25bps and its 95% "
            "interval including zero."
        ),
        feature_family=FEATURE_FAMILY,
        universe=(
            "newest liquid-universe snapshot (3,590 names passed on 2026-06-30), events from "
            "catalyst_watch's market-wide pass: SEC 8-K feed, Massive, Alpaca, Finnhub, "
            "EODHD news, Finnhub earnings surprises"
        ),
        horizon=f"entry within 2 sessions, exit at {p.holding_sessions} sessions or stop/target",
        success_criteria={
            "metric": "per-signal paired r_alert - r_control, fill to exit, net of spread and cost model",
            "min_pairs": 100,
            "evaluate_at": "100 pairs or 6 months from the experiment start, whichever is first; once",
            "interval": "95% moving-block bootstrap excludes zero, mean > 0",
            "correction": "HypothesisRegistry.required_evidence at evaluation time",
            "split_half": "sign agrees in both halves",
            "report": "raw N, effective N, effect size and interval beside any p-value",
            "stays_in_cash_counts_as": "zero return for that sleeve",
            "paper_accounts": "two Alpaca paper accounts, $10,000 each",
            "policy": {
                "materialities": sorted(p.materialities),
                "direction": p.direction,
                "max_alert_lag_hours": p.max_alert_lag.total_seconds() / 3600,
                "max_bar_age_sessions": p.max_bar_age_sessions,
                "holding_sessions": p.holding_sessions,
                "control_sessions": p.control_sessions,
                "slot_minutes": p.slot_minutes,
                "first_slot": p.first_slot.isoformat(),
                "close_margin_minutes": p.close_margin.total_seconds() / 60,
                "max_positions": p.max_positions,
                "invested_fraction": p.invested_fraction,
                "sizing": (
                    "shares = floor(min(base x risk_per_trade x (0.5 + conviction) / (price - stop), "
                    "base x max_position_fraction / price)); base = the smaller paper account at "
                    "the start, fixed; shares fixed once per signal, identical in both sleeves; "
                    "RiskManager may only cut them (sector, industry, cluster, exposure limits)"
                ),
                "conviction": (
                    "weighted mean of event (earnings surprise 1, high 2/3, medium 1/3), "
                    "corroboration (distinct sources from 24h before first sighting to sizing: "
                    "1->0, 2->0.5, 3+->1) and APEX ((composite-0.5)/0.25 clipped to [0,1]); "
                    "a missing APEX score is excluded and the weights renormalised"
                ),
                "risk_per_trade": p.risk_per_trade,
                "max_position_fraction": p.max_position_fraction,
                "conviction_weights": dict(p.conviction_weights),
                "apex_max_age_hours": p.apex_max_age.total_seconds() / 3600,
                "assumed_conviction": p.assumed_conviction,
                "collar": p.collar,
                "stop_sigmas": p.exits.stop_sigmas,
                "reward_ratio": p.exits.reward_ratio,
                "slot_salt": SLOT_SALT,
                "strategy_version": STRATEGY_VERSION,
            },
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="append to hypothesis_registry.jsonl")
    args = parser.parse_args()
    h = hypothesis()
    print(json.dumps(h.to_dict(), indent=2))
    registry = HypothesisRegistry(REGISTRY)
    existing = registry.get(h.hypothesis_id)
    if existing is not None:
        print(f"\nalready registered: {existing.hypothesis_id} ({existing.status})")
        return 0
    if not args.write:
        print(f"\nNOT registered (dry run). Id would be {h.hypothesis_id}; rerun with --write.")
        return 0
    saved = registry.register(h)
    print(f"\nregistered {saved.hypothesis_id}; trials in the registry: {registry.trials()}")
    print("\nEVIDENCE BAR the result must clear:")
    print(registry.required_evidence().render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
