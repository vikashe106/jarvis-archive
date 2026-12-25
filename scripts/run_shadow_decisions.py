"""Run the decision pipeline in shadow and journal every outcome.

The scheduler's docstring has always said it would "run the decision pipeline in
shadow so a record accumulates of what the system would have done". It never
did, because nothing joined the feature store to the pipeline and nothing
implemented the journal. Both exist now, so this is the job that closes the
loop.

It cannot trade. There is no broker in this process, no `ExecutionEngine`, and
the strategy it runs is RESEARCH state with a zero capital limit -- three
independent reasons, any one of which is sufficient. What it produces is a dated
record of what was ranked, what the gates said, and where each proposal stopped.

That record is worth accumulating now rather than when a strategy is ready,
because a shadow track record cannot be reconstructed after the fact. By then
the market has already moved and every judgement about what the system "would
have done" is made by someone who knows the answer.

**Expect every proposal to be blocked.** No feature family in this project has
produced a validated edge, so no ranking supplies `expected_edge_bps`, and the
risk manager refuses a signal that cannot be compared against holding cash. The
blocking histogram is the useful output: it says which gate is binding, and a
histogram concentrated entirely at one early stage means every later stage is
still unexercised.

    python scripts/run_shadow_decisions.py --feature slope_ma_200
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.core.clock import current_session, regular_session_window, utc_now
from jarvis.core.enums import (
    DataType,
    Provider,
    RegimeLabel,
    StrategyState,
)
from jarvis.core.market import Quote
from jarvis.core.portfolio import PortfolioState
from jarvis.core.provenance import Provenance
from jarvis.core.regime import RegimeState
from jarvis.core.strategy import StrategyDefinition
from jarvis.execution.engine import DecisionEngine
from jarvis.execution.journal import ShadowJournal
from jarvis.intelligence.permissions import permissions_for
from jarvis.intelligence.swing_signals import SwingRanker, SwingSignalConfig
from jarvis.providers.broker.earnings import load_calendar
from jarvis.risk.breakers import RiskState
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy

REPO = Path(__file__).resolve().parent.parent
PANEL = REPO / "data/panels/swing_panel.parquet"
JOURNAL = REPO / "data/shadow"


def provenance(data_type: DataType, symbol: str | None = None, *, stamp=None) -> Provenance:
    now = utc_now()
    return Provenance(
        provider=Provider.INTERNAL,
        data_type=data_type,
        symbol=symbol,
        event_time=stamp or now,
        retrieval_time=now,
        market_session=current_session(stamp or now),
    )


def latest_cross_section(feature: str) -> tuple[dt.date, pd.DataFrame]:
    """The most recent complete cross-section in the panel."""
    # Column-selective: a ten-year panel is several gigabytes and this
    # reads a handful of columns from it.
    keep = ["symbol", "date", feature, "close", "atr", "sector"]
    available = set(pq.ParquetFile(PANEL).schema.names)
    panel = pd.read_parquet(
        PANEL, columns=[c for c in keep if c in available]
    )
    date = panel["date"].max()
    frame = panel[panel["date"] == date]
    keep = ["symbol", feature, "close", "atr"]
    if "sector" in frame.columns:
        keep.append("sector")
    return date, frame[keep].dropna(subset=[feature, "close", "atr"])


def shadow_portfolio() -> PortfolioState:
    """A notional book. The real account is not consulted.

    Deliberate: a shadow run must not depend on the broker being reachable, and
    reading the live book here would make the record's meaning drift with
    whatever positions happen to be open for unrelated reasons.
    """
    return PortfolioState(
        provenance=provenance(DataType.PORTFOLIO),
        account_number="SHADOW",
        total_value=Decimal("10000"),
        equity_value=Decimal("0"),
        cash=Decimal("10000"),
        buying_power=Decimal("10000"),
        reconciled=True,
        positions=(),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", default="slope_ma_200")
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--regime", default="UNKNOWN")
    args = parser.parse_args()

    regime_label = RegimeLabel[args.regime]
    date, cross_section = latest_cross_section(args.feature)
    panel_day = pd.Timestamp(date).date()
    window = regular_session_window(panel_day)
    if window is None or window.end > utc_now():
        raise ValueError("missing or incomplete daily panel session")
    if cross_section.empty:
        print("no usable cross-section")
        return 0

    config = SwingSignalConfig(
        feature=args.feature,
        strategy_id="swing_shadow_v1",
        max_candidates=args.candidates,
    )
    ranker = SwingRanker(config)
    candidates = ranker.rank(cross_section)

    regime = RegimeState(
        provenance=provenance(DataType.QUOTE), label=regime_label, as_of=utc_now()
    )
    permissions = permissions_for(regime)
    proposals = ranker.to_proposals(
        candidates, regime=regime_label, permissions=permissions
    )

    print(f"SHADOW DECISIONS  {date}   feature={args.feature}")
    print("=" * 74)
    print(f"  cross-section {len(cross_section):,} names")
    print(f"  regime {regime_label.value}, gross risk "
          f"x{permissions.gross_risk_multiplier}")
    print(f"  ranked {len(candidates)}, proposals {len(proposals)}\n")

    if not proposals:
        journal = ShadowJournal(JOURNAL)
        for candidate in candidates:
            key = f"abstain:{panel_day}:{args.feature}:{regime_label.value}:{candidate.symbol}"
            journal.record_abstention(key, candidate.symbol, config.strategy_id,
                                      f"no proposal | regime {regime_label.value} | panel {panel_day}")
        print(f"  no proposals emitted | {len(candidates)} decisions checked for abstention")
        return 0

    # RESEARCH state and a zero capital limit. Either alone stops submission.
    strategy = StrategyDefinition(
        strategy_id=config.strategy_id,
        version=config.strategy_version,
        name="Swing shadow ranker",
        state=StrategyState.RESEARCH,
        capital_limit_usd=Decimal("0"),
        max_positions=config.max_candidates,
    )
    engine = DecisionEngine(RiskManager(RiskPolicy.load()))

    # The earnings calendar, finally fed. `RiskManager._earnings_blackout` has
    # been enforceable and unfed since it was written: it takes a
    # `next_earnings_at` that nothing supplied, so it was consulted on every
    # entry and refused none of them. The scheduler's earnings_calendar job
    # writes the file this reads -- and that job had never once succeeded, for
    # two separate reasons fixed tonight.
    #
    # An empty or missing calendar still reads as unknown rather than clear,
    # which is the behaviour before this existed. `age` is reported because a
    # calendar nobody refreshed does not fail loudly, it quietly stops refusing
    # anything.
    calendar = load_calendar()
    age = calendar.age()
    if len(calendar) == 0:
        print("earnings calendar EMPTY: the blackout gate will refuse nothing")
    else:
        stale = f", {age.days}d old" if age is not None else ""
        print(f"earnings calendar: {len(calendar)} symbols{stale}")
    journal = ShadowJournal(JOURNAL)
    portfolio = shadow_portfolio()
    # The operator's actual state, not a clean slate. A halt has to reach
    # the pipeline that would otherwise go on evaluating entries.
    risk_state = RiskState.load_default()

    print(f"  {'symbol':<8}{'score':>12}{'price':>10}{'stop':>10}  stopped at")
    for proposal in proposals:
        price = proposal.signal.reference_price
        quote = Quote(
            provenance=provenance(DataType.QUOTE, proposal.symbol, stamp=window.end),
            symbol=proposal.symbol,
            bid=None,
            ask=None,
            last_trade_price=price,
            last_trade_time=window.end,
            previous_close=price,
        )
        outcome = engine.evaluate_entry(
            proposal,
            strategy,
            portfolio,
            regime,
            quote,
            risk_state,
            earnings_calendar=calendar,
        )
        journal.record_decision(outcome, note=f"scheduled shadow run | synthetic panel {panel_day} | quote spread UNKNOWN")

        stopped = outcome.blockers[0][:38] if outcome.blockers else "reached the end"
        stop_price = proposal.exit_plan.stop_price if proposal.exit_plan else None
        score = proposal.signal.features.get(args.feature, float("nan"))
        print(f"  {proposal.symbol:<8}{score:>12.6f}{float(price):>10.2f}"
              f"{float(stop_price or 0):>10.2f}  {stopped}")

    print()
    print(journal.stats().render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
