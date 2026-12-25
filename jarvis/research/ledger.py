"""The research ledger.

Append-only record of every experiment, including the ones that failed and the
ones whose results were not trustworthy. Rejected research stays visible.

The purpose is not bookkeeping. It is to make one specific dishonesty hard:
running a hypothesis in twenty variations, publishing the variation that looked
best, and forgetting the other nineteen. That is how a backtest with no edge
becomes a strategy with capital. A ledger that records all twenty makes the
multiple-testing problem visible, and `deflated_sharpe` in the promotion
criteria is what prices it in.

Entries are never edited or deleted. A conclusion that later turns out wrong
gets a new entry superseding the old one, so the reasoning trail survives.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.core.clock import utc_now

DEFAULT_LEDGER = Path(__file__).resolve().parents[2] / "research_ledger.jsonl"


def current_git_commit() -> str | None:
    """The commit the experiment ran against, so it can be reproduced."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=DEFAULT_LEDGER.parent,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


@dataclass
class ResearchEntry:
    """One experiment. Verdict is mandatory; an unjudged result is not research."""

    hypothesis: str
    verdict: str  # adopt | reject | inconclusive | untrustworthy
    strategy_id: str | None = None
    strategy_version: str | None = None
    universe: str | None = None
    period: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    cost_assumptions: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    benchmark_comparison: dict[str, Any] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)
    adopt: bool = False
    notes: str = ""
    entry_type: str = "backtest"
    timestamp: dt.datetime = field(default_factory=utc_now)
    git_commit: str | None = field(default_factory=current_git_commit)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "entry_type": self.entry_type,
            "hypothesis": self.hypothesis,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "universe": self.universe,
            "period": self.period,
            "parameters": self.parameters,
            "cost_assumptions": self.cost_assumptions,
            "results": self.results,
            "benchmark_comparison": self.benchmark_comparison,
            "caveats": self.caveats,
            "verdict": self.verdict,
            "adopt": self.adopt,
            "notes": self.notes,
            "git_commit": self.git_commit,
        }


class ResearchLedger:
    """Append-only JSONL ledger."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_LEDGER

    def append(self, entry: ResearchEntry) -> None:
        if entry.adopt and entry.verdict != "adopt":
            raise ValueError(
                f"entry marks adopt=True with verdict {entry.verdict!r}; "
                "adoption requires an adopt verdict"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry.to_dict()) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return entries

    def count_tests_of(self, hypothesis_prefix: str) -> int:
        """How many times a hypothesis family has been tested.

        This is the multiple-testing counter. A family tested thirty times needs
        a far higher bar than one tested once, and without this number nobody
        can tell the difference.
        """
        return sum(
            1
            for e in self.read_all()
            if (e.get("hypothesis") or "").startswith(hypothesis_prefix)
        )

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.read_all():
            verdict = entry.get("verdict", "unknown")
            counts[verdict] = counts.get(verdict, 0) + 1
        return counts


def entry_from_result(
    result: Any,
    hypothesis: str,
    verdict: str,
    *,
    universe: str,
    caveats: list[str] | None = None,
    notes: str = "",
    adopt: bool = False,
) -> ResearchEntry:
    """Build a ledger entry from a BacktestResult."""
    summary = result.summary
    return ResearchEntry(
        hypothesis=hypothesis,
        verdict=verdict,
        strategy_id=result.strategy,
        universe=universe,
        period=f"{summary.start} to {summary.end}",
        parameters=dict(
            rebalance=result.config.rebalance,
            max_positions=result.config.max_positions,
            initial_capital=result.config.initial_capital,
        ),
        cost_assumptions=dict(
            assumed_spread_bps=result.config.assumed_spread_bps,
            illiquid_spread_bps=result.config.illiquid_spread_bps,
        ),
        results=dict(
            total_return=summary.total_return,
            cagr=summary.cagr,
            sharpe=summary.sharpe,
            sortino=summary.sortino,
            max_drawdown=summary.max_drawdown,
            trades=summary.trades.trades,
            total_costs=summary.total_costs,
            turnover=summary.turnover,
        ),
        benchmark_comparison=dict(
            benchmark=summary.benchmark,
            benchmark_total_return=summary.benchmark_total_return,
            excess=summary.excess_vs_benchmark,
            alpha=summary.alpha,
            beta=summary.beta,
            beat_benchmark=summary.beat_benchmark,
        ),
        caveats=list(caveats or []) + list(summary.warnings),
        adopt=adopt,
        notes=notes,
    )
