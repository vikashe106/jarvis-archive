"""Register, lock, run once, record. The lab's whole lifecycle.

    register  -> the spec's hash goes into hypothesis_registry.jsonl before any
                 data is read; the weekly cap is enforced here, because this is
                 the moment a hypothesis starts costing the family-wise budget
    run       -> refused unless the file still hashes to what was registered,
                 and refused if the hypothesis already has a result
    record    -> one appended line in research_ledger.jsonl, one result line in
                 the hypothesis registry, one plain-text report

A run that cannot get its data (no event file, no benchmark bars) records
nothing and stays pending: nothing was learned about the hypothesis, so it has
not been tested and must not be counted as though it had.
"""

from __future__ import annotations

import datetime as dt
import json
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from jarvis.core.clock import utc_now
from jarvis.paths import PACKAGE_ROOT, data_root
from jarvis.research.hypothesis_registry import (
    Hypothesis,
    HypothesisRegistry,
    HypothesisStatus,
    RegistryError,
)
from jarvis.research.ledger import ResearchEntry, ResearchLedger
from jarvis.research.signal_lab.compare import (
    ComparisonSpec,
    evaluate_comparison,
    load_lab_spec,
    wisdom_mark,
)
from jarvis.research.signal_lab.data import PanelError, load_panel, universe_symbols
from jarvis.research.signal_lab.evaluate import LabResult, build_trades, evaluate
from jarvis.research.signal_lab.signals import (
    event_file_candidates,
    price_rule_candidates,
)
from jarvis.research.signal_lab.spec import (
    EventFileSignal,
    PriceRuleSignal,
    SignalSpec,
    SpecError,
    spec_summary,
)
from jarvis.storage.bars import BarRepository

__all__ = [
    "MAX_NEW_HYPOTHESES_PER_WEEK",
    "LabError",
    "LabPaths",
    "RunOutcome",
    "find_registration",
    "nightly",
    "register",
    "run_spec",
]

# The ceiling on new hypotheses per rolling seven days. A caller may lower it
# (`effective_cap`) and never raise it: every registration is a trial, and a
# lab that could register fifty a night would push the corrected threshold out
# of reach for everything, including the one idea that was real.
MAX_NEW_HYPOTHESES_PER_WEEK = 2

LEDGER_ENTRY_TYPE = "signal_lab"
_KEY_ID = "signal_lab_spec_id"
_KEY_HASH = "signal_lab_spec_hash"
_KEY_BEHAVIOUR = "signal_lab_behaviour_hash"


class LabError(RuntimeError):
    """The lab refused, and says why."""


@dataclass
class LabPaths:
    specs_dir: Path
    registry: Path
    ledger: Path
    bars_root: Path
    data_root: Path
    reports_dir: Path

    @classmethod
    def default(cls) -> LabPaths:
        root = data_root()
        return cls(
            specs_dir=PACKAGE_ROOT / "hypotheses",
            registry=PACKAGE_ROOT / "hypothesis_registry.jsonl",
            ledger=PACKAGE_ROOT / "research_ledger.jsonl",
            bars_root=root / "historical",
            data_root=root,
            reports_dir=root / "research/signal_lab",
        )


@dataclass
class RunOutcome:
    spec_id: str
    hypothesis_id: str
    result: LabResult
    report: str
    report_path: Path | None
    recorded: bool
    ledger_entry: dict[str, Any] = field(default_factory=dict)


def effective_cap(requested: int | None) -> int:
    if requested is None:
        return MAX_NEW_HYPOTHESES_PER_WEEK
    return max(0, min(int(requested), MAX_NEW_HYPOTHESES_PER_WEEK))


def _is_lab(h: Hypothesis) -> bool:
    return _KEY_ID in h.success_criteria


def find_registration(registry: HypothesisRegistry, spec_id: str) -> Hypothesis | None:
    for h in registry.all():
        if h.success_criteria.get(_KEY_ID) == spec_id:
            return h
    return None


def _criteria(spec: SignalSpec | ComparisonSpec) -> dict[str, Any]:
    if isinstance(spec, ComparisonSpec):
        return spec.registration_criteria()
    return {
        "period": f"{spec.period_start} to {spec.period_end}",
        "benchmark": spec.benchmark,
        "cost_round_trip_bps": spec.costs.round_trip_bps,
        **{f"threshold_{k}": v for k, v in asdict(spec.thresholds).items()},
    }


def _horizon(spec: SignalSpec | ComparisonSpec) -> str:
    if isinstance(spec, ComparisonSpec):
        return spec.horizon_label
    return f"{spec.trade.horizon_sessions} sessions"


def register(spec: SignalSpec | ComparisonSpec, registry: HypothesisRegistry, *,
             now: dt.datetime | None = None, cap: int | None = None) -> Hypothesis:
    """Pre-register a spec. Idempotent for an unchanged file; refuses a changed one."""
    now = now or utc_now()
    existing = find_registration(registry, spec.id)
    if existing is not None:
        if existing.success_criteria.get(_KEY_HASH) != spec.spec_hash:
            raise LabError(
                f"{spec.id} changed after it was registered as "
                f"{existing.hypothesis_id} (hash "
                f"{existing.success_criteria.get(_KEY_HASH, '?')[:12]} -> "
                f"{spec.spec_hash[:12]}). A registered spec is frozen; write a new "
                "spec with a new id, and it will count as a new trial."
            )
        return existing

    for h in registry.all():
        if _is_lab(h) and h.success_criteria.get(_KEY_BEHAVIOUR) == spec.behaviour_hash:
            raise LabError(
                f"{spec.id} defines the same experiment as "
                f"{h.success_criteria.get(_KEY_ID)} ({h.hypothesis_id}); a renamed "
                "copy is a re-run, not a new hypothesis."
            )

    limit = effective_cap(cap)
    week_ago = now - dt.timedelta(days=7)
    recent = [h for h in registry.all() if _is_lab(h) and h.registered_at >= week_ago]
    if len(recent) >= limit:
        raise LabError(
            f"weekly cap reached: {len(recent)} signal-lab hypotheses registered in "
            f"the last 7 days (cap {limit}). {spec.id} waits; every extra trial "
            "raises the bar for every result after it."
        )

    criteria = {
        _KEY_ID: spec.id,
        _KEY_HASH: spec.spec_hash,
        _KEY_BEHAVIOUR: spec.behaviour_hash,
        "drafted_by": spec.drafted_by,
        **_criteria(spec),
    }
    hypothesis = Hypothesis(
        statement=spec.title,
        prediction=spec.prediction,
        feature_family=spec.feature_family,
        universe=spec.describe_universe(),
        horizon=_horizon(spec),
        success_criteria=criteria,
        registered_at=now,
    )
    try:
        return registry.register(hypothesis)
    except RegistryError as exc:
        raise LabError(str(exc)) from exc


# -- running ------------------------------------------------------------------


def _prior_lab_p_values(ledger: ResearchLedger, exclude_spec: str) -> list[float]:
    """Primary p-values of every earlier lab run, other than this spec's own.

    Its own recorded run is excluded so that a --no-record reproduction sees the
    same family of trials the original run saw, and so reproduces its numbers.
    """
    out = []
    for entry in ledger.read_all():
        if entry.get("entry_type") != LEDGER_ENTRY_TYPE:
            continue
        if entry.get("strategy_id") == exclude_spec:
            continue
        p = ((entry.get("results") or {}).get("stats") or {}).get("primary_p_one_sided")
        if isinstance(p, int | float):
            out.append(float(p))
    return out


def _window(spec: SignalSpec) -> tuple[dt.date, dt.date]:
    """Calendar span to load: the period plus what the rule needs either side."""
    sessions_before = spec.universe.liquidity_lookback + 5
    if isinstance(spec.signal, PriceRuleSignal):
        sessions_before += spec.signal.lookback
    days_before = int(sessions_before * 1.6) + 10
    days_after = int(spec.trade.horizon_sessions * 1.6) + 10
    return (spec.period_start - dt.timedelta(days=days_before),
            spec.period_end + dt.timedelta(days=days_after))


def _status_for(result: LabResult) -> HypothesisStatus:
    if result.gate_passed:
        return HypothesisStatus.TESTED_SUPPORTED
    if result.verdict == "reject":
        return HypothesisStatus.TESTED_REJECTED
    return HypothesisStatus.TESTED_INCONCLUSIVE


def run_spec(spec: SignalSpec | ComparisonSpec, paths: LabPaths, *, record: bool = True,
             now: dt.datetime | None = None) -> RunOutcome:
    now = now or utc_now()
    registry = HypothesisRegistry(paths.registry)
    ledger = ResearchLedger(paths.ledger)

    registration = find_registration(registry, spec.id)
    if registration is None:
        raise LabError(f"{spec.id} is not registered; register it before any data is read")
    if registration.success_criteria.get(_KEY_HASH) != spec.spec_hash:
        raise LabError(
            f"{spec.id} no longer matches its registration "
            f"{registration.hypothesis_id}; the run is refused. Changing a spec after "
            "registering it is how a rejection becomes a success."
        )
    if record and registration.status.is_tested:
        raise LabError(
            f"{spec.id} was already tested ({registration.status}); a second recorded "
            "run would be a re-roll. Use --no-record to reproduce it."
        )

    if isinstance(spec, ComparisonSpec):
        return _run_comparison(spec, paths, registration, registry, ledger,
                               record=record, now=now)

    repo = BarRepository(paths.bars_root)
    start, end = _window(spec)
    symbols = universe_symbols(repo, spec.universe.source, spec.universe.symbols)
    panel = load_panel(repo, symbols=symbols, benchmark=spec.benchmark, start=start,
                       end=end, min_price=spec.universe.min_price)
    eligible = panel.eligibility(spec.universe.min_price,
                                 spec.universe.min_median_dollar_volume,
                                 spec.universe.liquidity_lookback)
    if isinstance(spec.signal, EventFileSignal):
        candidates = event_file_candidates(spec.signal, panel, paths.data_root)
    else:
        candidates = price_rule_candidates(spec.signal, panel)
    trades = build_trades(spec, panel, candidates, eligible)

    prior = _prior_lab_p_values(ledger, exclude_spec=spec.id)
    others = registry.trials() - (1 if registration.status.is_tested else 0)
    unknown = max(0, others - len(prior))
    result = evaluate(spec, panel, trades, eligible, prior_p_values=prior,
                      unknown_prior_trials=unknown)

    report = render_report(spec, registration.hypothesis_id, result, now=now,
                           recorded=record)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if record else "_unrecorded"
    report_path = paths.reports_dir / f"{spec.id}_{now:%Y%m%d}{suffix}.txt"
    report_path.write_text(report, encoding="utf-8")

    entry: dict[str, Any] = {}
    if record:
        research = ResearchEntry(
            entry_type=LEDGER_ENTRY_TYPE,
            hypothesis=f"{registration.hypothesis_id}: {spec.title} [{spec.id}]",
            verdict=result.verdict,
            strategy_id=spec.id,
            strategy_version=spec.spec_hash[:12],
            universe=spec.describe_universe(),
            period=f"{spec.period_start} to {spec.period_end}",
            parameters=spec_summary(spec),
            cost_assumptions=asdict(spec.costs),
            results=result.to_dict(),
            benchmark_comparison={
                "benchmark": spec.benchmark,
                "mean_net_bps": result.stats.get("mean_net_bps"),
            },
            caveats=result.caveats,
            adopt=False,
            notes=("PASSED the five-test gate; adoption is a human edit to "
                   "strategy_registry.yaml." if result.gate_passed else
                   "Signal lab run. The lab cannot adopt or trade."),
            timestamp=now,
        )
        ledger.append(research)
        entry = research.to_dict()
        registry.record_result(
            registration.hypothesis_id,
            _status_for(result),
            {"ledger_entry_type": LEDGER_ENTRY_TYPE, **_registry_summary(result)},
            conclusion=f"{result.verdict}; gate {'PASS' if result.gate_passed else 'FAIL'}",
        )
    return RunOutcome(spec_id=spec.id, hypothesis_id=registration.hypothesis_id,
                      result=result, report=report, report_path=report_path,
                      recorded=record, ledger_entry=entry)


def _run_comparison(spec: ComparisonSpec, paths: LabPaths, registration: Hypothesis,
                    registry: HypothesisRegistry, ledger: ResearchLedger, *,
                    record: bool, now: dt.datetime) -> RunOutcome:
    repo = BarRepository(paths.bars_root)
    prior = _prior_lab_p_values(ledger, exclude_spec=spec.id)
    others = registry.trials() - (1 if registration.status.is_tested else 0)
    unknown = max(0, others - len(prior))
    result = evaluate_comparison(spec, repo, prior_p_values=prior,
                                 unknown_prior_trials=unknown)
    report = render_comparison_report(spec, registration.hypothesis_id, result,
                                      now=now, recorded=record)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if record else "_unrecorded"
    report_path = paths.reports_dir / f"{spec.id}_{now:%Y%m%d}{suffix}.txt"
    report_path.write_text(report, encoding="utf-8")

    entry: dict[str, Any] = {}
    if record:
        oos = result.stats.get("oos") or {}
        research = ResearchEntry(
            entry_type=LEDGER_ENTRY_TYPE,
            hypothesis=f"{registration.hypothesis_id}: {spec.title} [{spec.id}]",
            verdict=result.verdict,
            strategy_id=spec.id,
            strategy_version=spec.spec_hash[:12],
            universe=spec.describe_universe(),
            period=spec.registration_criteria()["period"],
            parameters={"spec_id": spec.id, "spec_hash": spec.spec_hash,
                        "behaviour_hash": spec.behaviour_hash, "spec": spec.to_dict()},
            cost_assumptions={"model": spec.costs.label},
            results=result.to_dict(),
            benchmark_comparison={
                "benchmark": spec.benchmark,
                "discovery_effect_bps": result.stats.get("mean_net_bps"),
                "oos_effect_bps": oos.get("effect_bps"),
                "oos_sign": oos.get("sign"),
            },
            caveats=result.caveats,
            adopt=False,
            notes=(f"Signal lab comparison. Gate decided on discovery only; out-of-sample "
                   f"{oos.get('sign')}. Trading-wisdom mark by the frozen rule: "
                   f"{wisdom_mark(result)}. The lab cannot adopt or trade."),
            timestamp=now,
        )
        ledger.append(research)
        entry = research.to_dict()
        registry.record_result(
            registration.hypothesis_id,
            _status_for(result),
            {"ledger_entry_type": LEDGER_ENTRY_TYPE,
             "primary_p_one_sided": result.stats.get("primary_p_one_sided"),
             "holm_adjusted_p": (result.stats.get("multiple_testing") or {}).get("adjusted_p"),
             "discovery_effect_bps": result.stats.get("mean_net_bps"),
             "oos_effect_bps": oos.get("effect_bps"),
             "oos_confirmed": oos.get("confirmed"),
             "wisdom_mark": wisdom_mark(result),
             "gates": {g.test: g.passed for g in result.gates}},
            conclusion=f"{result.verdict}; gate {'PASS' if result.gate_passed else 'FAIL'}; "
                       f"out-of-sample {oos.get('sign')}",
        )
    return RunOutcome(spec_id=spec.id, hypothesis_id=registration.hypothesis_id,
                      result=result, report=report, report_path=report_path,
                      recorded=record, ledger_entry=entry)


def _registry_summary(result: LabResult) -> dict[str, Any]:
    stats = result.stats
    return {
        "mean_net_bps": stats.get("mean_net_bps"),
        "primary_p_one_sided": stats.get("primary_p_one_sided"),
        "holm_adjusted_p": (stats.get("multiple_testing") or {}).get("adjusted_p"),
        "trades": result.counts.get("trades"),
        "signal_dates": result.counts.get("signal_dates"),
        "gates": {g.test: g.passed for g in result.gates},
    }


# -- reporting ------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_report(spec: SignalSpec, hypothesis_id: str, result: LabResult, *,
                  now: dt.datetime, recorded: bool) -> str:
    """Plain text. No markdown: this is read in a terminal and in notepad."""
    wrap = textwrap.TextWrapper(width=88, subsequent_indent="    ")
    lines = [
        "JARVIS SIGNAL LAB",
        "=" * 88,
        f"spec          {spec.id}  ({hypothesis_id})",
        f"title         {spec.title}",
        f"drafted by    {spec.drafted_by}; registered {spec.registered}",
        f"spec hash     {spec.spec_hash[:16]}  (locked at registration)",
        f"period        {spec.period_start} to {spec.period_end}",
        f"run at        {now:%Y-%m-%d %H:%M} UTC  ({'recorded' if recorded else 'NOT recorded'})",
        "",
        f"VERDICT       {result.verdict.upper()}   five-test gate: "
        f"{'PASS' if result.gate_passed else 'FAIL'}",
        "",
        "THE FIVE TESTS",
    ]
    for gate in result.gates:
        mark = "pass" if gate.passed else "FAIL"
        lines.append(wrap.fill(f"  [{mark}] {gate.test}: {gate.detail}"))

    stats = result.stats
    if stats:
        hac, boot = stats["hac"], stats["bootstrap"]
        placebo, mt = stats["placebo"], stats["multiple_testing"]
        dsr = stats["deflated_sharpe"]
        lines += [
            "",
            "NUMBERS (net of costs, per signal date unless stated)",
            f"  mean net excess        {stats['mean_net_bps']:+.1f} bps",
            f"  mean at stress cost    {stats['mean_net_stress_bps']:+.1f} bps",
            f"  gross excess           {stats['mean_gross_excess_bps']:+.1f} bps",
            f"  per-trade mean net     {stats['trade_mean_net_bps']:+.1f} bps "
            f"(hit rate {stats['hit_rate_net']:.1%})",
            f"  bootstrap 95% CI       [{boot['ci95_bps'][0]:+.1f}, "
            f"{boot['ci95_bps'][1]:+.1f}] bps, block {boot['block']} dates, "
            f"p {boot['p_one_sided']:.4f}",
            f"  Newey-West             t {hac['t']:.2f}, lags {hac['lags']}, "
            f"p {hac['p_one_sided']:.4f} (one-sided)",
            f"  Holm, all trials       adjusted p {mt['adjusted_p']:.4f} over "
            f"{mt['trials']} trials ({mt['prior_trials_without_p']} counted at p=1)",
            f"  deflated Sharpe        {_fmt(dsr.get('probability'))} "
            f"(annualised Sharpe {_fmt(dsr.get('annualised_sharpe'))})",
        ]
        if placebo.get("assessed"):
            lines.append(
                f"  random-name placebo    observed beats {placebo['percentile_of_observed']:.1%}"
                f" of {placebo['draws']}; null mean {placebo['null_mean'] * 1e4:+.1f} bps,"
                f" null p95 {placebo['null_p95'] * 1e4:+.1f} bps"
            )
        lines.append(
            "  halves                 "
            + " / ".join(f"{v:+.1f}" for v in stats["halves_mean_net_bps"]) + " bps"
        )
        lines.append(f"  effective sample size  {stats['effective_sample_size']:.0f} "
                     f"of {result.counts['signal_dates']} signal dates")
        folds = stats["walk_forward"]["folds"]
        if folds:
            lines.append("  walk-forward folds (purged in sessions)")
            for f in folds:
                lines.append(f"    {f['start']} to {f['end']}  {f['dates']:>4} dates  "
                             f"{f['mean_net_bps']:+.1f} bps")

    counts = result.counts
    lines += [
        "",
        "SAMPLE",
        f"  trades {counts['trades']} on {counts['signal_dates']} signal dates, "
        f"{counts['symbols']} symbols; panel {counts['panel_symbols']} symbols",
        "  dropped, by reason (an unpriced event is evidence about the data):",
    ]
    for reason, n in counts["dropped"].items():
        lines.append(f"    {reason:<40} {n}")
    lines += ["", "CAVEATS"]
    lines += [wrap.fill(f"  - {c}") for c in result.caveats]
    lines += [
        "",
        "This lab cannot trade. It imports nothing from the execution path and never",
        "writes strategy_registry.yaml. Adoption, if ever, is a human edit there.",
        "",
    ]
    return "\n".join(lines)


def _ci(b: dict[str, Any]) -> str:
    lo, hi = b["ci95_bps"]
    return f"[{lo:+.1f}, {hi:+.1f}] bps, {b['months']} months, p {b['p_one_sided']:.4f}"


def render_comparison_report(spec: ComparisonSpec, hypothesis_id: str, result: LabResult,
                             *, now: dt.datetime, recorded: bool) -> str:
    """Plain text for a two-group spec: discovery decides, out-of-sample is shown."""
    wrap = textwrap.TextWrapper(width=88, subsequent_indent="    ")
    p = spec.periods
    stats = result.stats
    lines = [
        "JARVIS SIGNAL LAB -- COMPARISON",
        "=" * 88,
        f"spec          {spec.id}  ({hypothesis_id})",
        f"title         {spec.title}",
        f"design        {spec.design.kind}; drafted by {spec.drafted_by}; "
        f"registered {spec.registered}",
        f"spec hash     {spec.spec_hash[:16]}  (locked at registration)",
        f"discovery     {p.discovery_start} to {p.discovery_end}  (decides the gate)",
        f"out of sample {p.oos_start} to {p.oos_end}  (reported, never re-tuned)",
        f"costs         {spec.costs.label}",
        f"run at        {now:%Y-%m-%d %H:%M} UTC  ({'recorded' if recorded else 'NOT recorded'})",
        "",
        f"VERDICT       {result.verdict.upper()}   five-test gate: "
        f"{'PASS' if result.gate_passed else 'FAIL'}",
        f"OUT OF SAMPLE {(stats.get('oos') or {}).get('sign', '?')}"
        + ("  (confirmed)" if (stats.get("oos") or {}).get("confirmed") else
           "  (not confirmed)"),
        f"WISDOM MARK   {wisdom_mark(result)}  (frozen rule: failed = gate FAIL and "
        "OOS not confirmed)",
        "",
        "THE FIVE TESTS (discovery)",
    ]
    for gate in result.gates:
        mark = "pass" if gate.passed else "FAIL"
        lines.append(wrap.fill(f"  [{mark}] {gate.test}: {gate.detail}"))

    if "per_horizon" in stats:
        sign_word = "lower" if spec.design.direction == "lower" else "higher"
        lines += ["", f"NUMBERS (effect = how much {sign_word} the forward return is on "
                      "signal days; positive = as predicted)"]
        for h, block in stats["per_horizon"].items():
            for label in ("discovery", "out_of_sample"):
                b = block[label]
                lines += [
                    f"  {h}-session, {label}",
                    f"    signal days {b['signal_days']} in {b['episodes']} episodes; "
                    f"other days {b['other_days']}",
                    f"    mean forward return  signal {b['mean_signal_bps']:+.1f} bps, "
                    f"other {b['mean_other_bps']:+.1f} bps",
                    f"    effect               {b['effect_bps']:+.1f} bps",
                    f"    month bootstrap      {_ci(b['bootstrap'])}",
                    f"    Newey-West           t {b['nw']['t']:.2f}, lags {b['nw']['lags']}, "
                    f"p {b['nw']['p_one_sided']:.4f}",
                    "    halves               "
                    + " / ".join(f"{x:+.1f}" for x in b["halves_effect_bps"]) + " bps",
                ]
            pl = block["placebo"]
            if pl.get("assessed"):
                lines.append(f"    placebo (discovery)  beats {pl['percentile_of_observed']:.1%}"
                             f" of {pl['draws']} circular shifts")
    else:
        for label, key in (("discovery", "discovery"), ("out_of_sample", "out_of_sample_detail")):
            b = stats.get(key) or {}
            if not b.get("assessed"):
                lines += ["", f"{label.upper()}: no trades"]
                continue
            d = spec.design
            lines += [
                "",
                f"{label.upper()} (net of ADV-ladder costs vs {spec.benchmark}, per entry date)",
                f"  {d.arm_a.name:<10} trades {b['trades']['a']:>6} on {b['dates']['a']:>5} "
                f"dates, mean net {b['mean_net_bps']['a']:+.1f} bps, mean cost "
                f"{b['mean_cost_bps']['a']:.0f} bps",
                f"  {d.arm_b.name:<10} trades {b['trades']['b']:>6} on {b['dates']['b']:>5} "
                f"dates, mean net {b['mean_net_bps']['b']:+.1f} bps, mean cost "
                f"{b['mean_cost_bps']['b']:.0f} bps",
                f"  difference       {b['effect_bps']:+.1f} bps net "
                f"(gross {b['gross_effect_bps']:+.1f}, stress {b['stress_effect_bps']:+.1f})",
                f"  month bootstrap  {_ci(b['bootstrap'])}",
                f"  Newey-West       t {b['nw']['t']:.2f}, lags {b['nw']['lags']}, "
                f"p {b['nw']['p_one_sided']:.4f}",
                "  halves           " + " / ".join(f"{x:+.1f}" for x in b["halves_effect_bps"])
                + " bps",
                "  by benchmark     " + ", ".join(
                    f"{k} {v:+.1f}" for k, v in b["by_benchmark_effect_bps"].items()) + " bps",
            ]
        pl = stats.get("placebo") or {}
        if pl.get("assessed"):
            lines.append(f"  placebo (discovery) beats {pl['percentile_of_observed']:.1%} of "
                         f"{pl['draws']} within-month label shuffles")
        for label, meta in (result.counts or {}).items():
            if not isinstance(meta, dict):
                continue
            lines.append(f"  {label} sample: panel {meta.get('panel_symbols')} symbols; "
                         f"exited early {meta.get('exited_early')}")
            for reason, n in (meta.get("dropped") or {}).items():
                lines.append(f"    {reason:<40} {n}")

    mt = stats.get("multiple_testing") or {}
    if mt:
        lines += ["", f"Holm across all trials: adjusted p {mt['adjusted_p']:.4f} over "
                      f"{mt['trials']} ({mt['prior_trials_without_p']} counted at p=1)"]
    lines += ["", "CAVEATS"]
    lines += [wrap.fill(f"  - {c}") for c in result.caveats]
    lines += [
        "",
        "This lab cannot trade. It imports nothing from the execution path and never",
        "writes strategy_registry.yaml. Adoption, if ever, is a human edit there.",
        "",
    ]
    return "\n".join(lines)


# -- the nightly pass -----------------------------------------------------------


def nightly(paths: LabPaths, *, now: dt.datetime | None = None,
            cap: int | None = None, record: bool = True) -> str:
    """Register what is new (up to the cap), run what is registered and pending."""
    now = now or utc_now()
    registry = HypothesisRegistry(paths.registry)
    lines = [f"signal lab nightly {now:%Y-%m-%d %H:%M} UTC, cap "
             f"{effective_cap(cap)}/week"]
    specs = sorted(paths.specs_dir.glob("*.yaml")) if paths.specs_dir.exists() else []
    if not specs:
        lines.append(f"  no specs in {paths.specs_dir}")
    for path in specs:
        try:
            spec = load_lab_spec(path)
        except SpecError as exc:
            lines.append(f"  INVALID   {path.name}: {exc}")
            continue
        try:
            registration = register(spec, registry, now=now, cap=cap)
        except LabError as exc:
            lines.append(f"  REFUSED   {spec.id}: {exc}")
            continue
        if registration.status.is_tested:
            lines.append(f"  done      {spec.id}: {registration.status}")
            continue
        try:
            outcome = run_spec(spec, paths, record=record, now=now)
        except (LabError, PanelError) as exc:
            lines.append(f"  BLOCKED   {spec.id}: {exc} (stays pending; nothing recorded)")
            continue
        r = outcome.result
        mean = r.stats.get("mean_net_bps")
        lines.append(
            f"  TESTED    {spec.id}: {r.verdict}, gate {'PASS' if r.gate_passed else 'FAIL'}"
            + (f", {mean:+.1f} bps net" if isinstance(mean, float) else "")
            + f" -> {outcome.report_path}"
        )
    summary = "\n".join(lines) + "\n"
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    (paths.reports_dir / f"nightly_{now:%Y%m%d}.txt").write_text(summary, encoding="utf-8")
    return summary


def status(paths: LabPaths) -> str:
    registry = HypothesisRegistry(paths.registry)
    rows = [h for h in registry.all() if _is_lab(h)]
    lines = [f"signal lab: {len(rows)} registered, "
             f"{sum(h.status.is_tested for h in rows)} tested; "
             f"{registry.trials()} trials in the whole registry"]
    for h in sorted(rows, key=lambda h: h.registered_at):
        lines.append(f"  {h.success_criteria[_KEY_ID]:<40} {h.hypothesis_id}  "
                     f"{h.status}  registered {h.registered_at:%Y-%m-%d}")
    return "\n".join(lines)


def to_json(outcome: RunOutcome) -> str:
    return json.dumps({"spec_id": outcome.spec_id, "hypothesis_id": outcome.hypothesis_id,
                       **outcome.result.to_dict()}, indent=2, default=str)
