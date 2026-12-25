"""
Research governance — the chokepoint that decides whether a signal is allowed to
influence a live recommendation.

This is the firm's brain. Every candidate signal must arrive with a PRE-DECLARED
spec (hypothesis, universe, benchmark, costs, holding period, success criteria,
model_version) AND a measured result. `evaluate()` applies fixed KILL and
ADOPTION criteria and returns a status. Nothing reaches portfolio construction
unless its status is ADOPTED. A signal can NEVER be adopted without a
model_version (so adoption is always tied to a reproducible config).

Pure + unit-tested. Persists a registry so a signal's standing status survives
across sessions. The standing example is the insider signal, which — per the
full survivorship/benchmark/cost/unpriceable verdict — comes out WATCHLIST: real
information, not tradable. The gate exists to keep that honest.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

REGISTRY = Path.home() / ".research_registry.json"

# fixed thresholds — declared here, not tuned per signal
MIN_N = 150                 # too-small sample below this
MIN_CLUSTERS = 8            # independent bets (e.g. months) below this = untrustworthy
MAX_UNPRICEABLE_GAP = 0.15  # >15% of events unpriceable = survivorship-untrustworthy
ALPHA = 0.05

STATUSES = ("adopted", "candidate", "watchlist", "rejected", "archive")


@dataclass
class SignalSpec:
    """Everything that MUST be pre-declared before results are looked at."""
    signal_id: str
    hypothesis: str
    rationale: str               # economic reason it could work
    universe: str
    benchmark: str               # the CORRECT benchmark (e.g. IWN for small-value)
    costs: str                   # the cost model used
    holding_period: str
    primary_metric: str
    max_tuning: str              # how much tuning is allowed before it's overfit
    model_version: str = ""      # REQUIRED for adoption (reproducible config hash/id)


@dataclass
class SignalResult:
    """Measured outcomes from the validation gauntlet."""
    n: int = 0
    n_clusters: int = 0
    p_value: float = 1.0
    ci_low: float = -1.0
    after_cost_alpha: float = 0.0          # vs the CORRECT benchmark, after real costs
    beats_correct_benchmark: bool = False
    both_halves_positive: bool = False
    survives_liquidity_cost: bool = False
    survives_pessimistic_unpriceable: bool = False
    survives_multiple_testing: bool = False     # p <= Bonferroni across cells tested
    unpriceable_gap: float = 0.0
    single_bucket_only: bool = False       # works in only one month/sector/ticker
    survivorship_capped_only: bool = False
    effect_worth_after_tax: bool = False


@dataclass
class Verdict:
    status: str
    can_adopt: bool
    kill_reasons: list = field(default_factory=list)
    adoption_failures: list = field(default_factory=list)
    redeeming: list = field(default_factory=list)


def evaluate(spec: SignalSpec, r: SignalResult) -> Verdict:
    """Apply kill + adoption criteria. Order: hard kills first, then adoption."""
    kills, fails, redeem = [], [], []

    # ---- KILL criteria ----
    if not r.both_halves_positive:
        kills.append("fails out-of-sample in at least one half")
    if not r.beats_correct_benchmark:
        kills.append(f"does not beat the correct benchmark ({spec.benchmark}) after costs")
    if r.survivorship_capped_only:
        kills.append("relies on a survivorship-capped universe only")
    if r.n < MIN_N:
        kills.append(f"sample too small (n={r.n} < {MIN_N})")
    if r.n_clusters < MIN_CLUSTERS:
        kills.append(f"too few independent clusters ({r.n_clusters} < {MIN_CLUSTERS})")
    if not r.survives_liquidity_cost:
        kills.append("disappears under liquidity-aware costs")
    if r.single_bucket_only:
        kills.append("only works in one month/sector/ticker")
    if not r.survives_pessimistic_unpriceable:
        kills.append("fails the pessimistic unpriceable scenario")
    if r.unpriceable_gap > MAX_UNPRICEABLE_GAP:
        kills.append(f"unpriceable gap {r.unpriceable_gap:.0%} > {MAX_UNPRICEABLE_GAP:.0%} "
                     "(survivorship-untrustworthy)")

    # ---- ADOPTION criteria (all required) ----
    checks = {
        "positive after costs": r.after_cost_alpha > 0,
        "beats correct benchmark": r.beats_correct_benchmark,
        "positive in both OOS halves": r.both_halves_positive,
        f"cluster-bootstrap p<={ALPHA}": r.p_value <= ALPHA,
        "CI lower bound > 0": r.ci_low > 0,
        f"clusters>={MIN_CLUSTERS}": r.n_clusters >= MIN_CLUSTERS,
        f"n>={MIN_N}": r.n >= MIN_N,
        "survives liquidity cost": r.survives_liquidity_cost,
        "survives pessimistic unpriceable": r.survives_pessimistic_unpriceable,
        "survives multiple testing": r.survives_multiple_testing,
        f"unpriceable gap<={MAX_UNPRICEABLE_GAP:.0%}": r.unpriceable_gap <= MAX_UNPRICEABLE_GAP,
        "effect worth trading after tax/costs": r.effect_worth_after_tax,
    }
    fails = [k for k, ok in checks.items() if not ok]
    has_version = bool(spec.model_version)
    if not has_version:
        fails.append("missing model_version (cannot adopt without a reproducible config)")
    can_adopt = (not fails)

    # redeeming evidence: real information even if not tradable
    if r.after_cost_alpha > 0 and r.both_halves_positive:
        redeem.append("positive after-cost effect in both halves (real information)")
    if r.beats_correct_benchmark:
        redeem.append("survives the correct (factor-matched) benchmark")

    # ---- status ----
    if can_adopt:
        status = "adopted"
    elif not kills and r.p_value <= ALPHA:
        status = "candidate"          # clean but e.g. fails multiple-testing only
    elif redeem:
        status = "watchlist"          # has merit but a kill criterion bars trading
    else:
        status = "rejected"
    return Verdict(status, can_adopt, kills, fails, redeem)


# --------------------------------------------------------------------------- #
# registry persistence
# --------------------------------------------------------------------------- #
# governance status -> research_queue outcome. WATCHLIST is a failure there:
# "real information, not tradable" does not pay for the research that found it.
QUEUE_OUTCOME = {"adopted": "success", "watchlist": "failure", "rejected": "failure",
                 "candidate": "pending", "archive": "inconclusive"}


def register(spec: SignalSpec, r: SignalResult, path: Path = REGISTRY,
             block: str | None = None, queue_path: Path | None = None) -> Verdict:
    """Evaluate + persist. If `block` is given, also record the outcome in the
    DORADO research queue so the block's conditional PoS updates."""
    v = evaluate(spec, r)
    if block:
        import research_queue as rq
        rq.record_outcome(spec.signal_id, block, QUEUE_OUTCOME[v.status],
                          note=f"governance: {v.status}", source=spec.model_version,
                          path=queue_path or rq.QUEUE_PATH)
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "spec": asdict(spec),
           "result": asdict(r), "status": v.status, "can_adopt": v.can_adopt,
           "kill_reasons": v.kill_reasons, "adoption_failures": v.adoption_failures}
    reg = {}
    if path.exists():
        try:
            reg = json.loads(path.read_text())
        except Exception:
            reg = {}
    reg[spec.signal_id] = rec
    try:
        path.write_text(json.dumps(reg, indent=2))
    except Exception:
        pass
    return v


def status_of(signal_id: str, path: Path = REGISTRY) -> str:
    if not path.exists():
        return "unknown"
    try:
        return json.loads(path.read_text()).get(signal_id, {}).get("status", "unknown")
    except Exception:
        return "unknown"


def adopted_signals(path: Path = REGISTRY) -> list[str]:
    if not path.exists():
        return []
    try:
        reg = json.loads(path.read_text())
        return [sid for sid, r in reg.items() if r.get("status") == "adopted"]
    except Exception:
        return []


# --------------------------------------------------------------------------- #
# the standing real case: insider open-market buying (the verdict gate in action)
# --------------------------------------------------------------------------- #
def insider_spec_result():
    spec = SignalSpec(
        signal_id="insider_open_market_buy",
        hypothesis="SEC Form 4 open-market insider purchases predict forward excess return",
        rationale="insiders have private information; documented modest predictive literature",
        universe="EDGAR full Form-4 census 2016-2022 (survivorship-free discovery)",
        benchmark="IWN (small-value) + SPY/QQQ/IWM", costs="ADV-bucket liquidity model",
        holding_period="5-90 trading days", primary_metric="cluster-bootstrap net excess",
        max_tuning="pre-declared variations only; no threshold tuning",
        model_version="insider_verdict.py@2026-06-14")
    # measured (insider_verdict.py): survives benchmark, DIES under liquidity cost,
    # 38% unpriceable gap, fails Bonferroni & CI>0 after real costs.
    res = SignalResult(
        n=1245, n_clusters=84, p_value=0.41, ci_low=-0.01,
        after_cost_alpha=0.0046, beats_correct_benchmark=True,
        both_halves_positive=True, survives_liquidity_cost=False,
        survives_pessimistic_unpriceable=False, survives_multiple_testing=False,
        unpriceable_gap=0.38, single_bucket_only=False,
        survivorship_capped_only=False, effect_worth_after_tax=False)
    return spec, res


def main() -> int:
    spec, res = insider_spec_result()
    v = register(spec, res)
    print(f"insider_open_market_buy -> STATUS: {v.status.upper()}  (can_adopt={v.can_adopt})")
    print("  kill reasons:")
    for k in v.kill_reasons:
        print(f"    - {k}")
    print("  redeeming:")
    for k in v.redeeming:
        print(f"    + {k}")
    print(f"\n  adopted signals currently live: {adopted_signals() or 'NONE (correct)'}")
    try:                                    # where should research effort go next?
        import research_queue as rq
        q = rq.load_queue()
        print("\n" + rq.format_report(q, rq.analyze(q)))
    except Exception as e:                  # the queue is advisory; never break the gate
        print(f"\n  (research queue unavailable: {e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
