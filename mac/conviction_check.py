"""
Conviction check: the pre-trade checklist from trading_wisdom, run on a real
TradeProposal plus a few sentences only you can write.

"Conviction" here is not a feeling of certainty. Douglas's whole argument is
that the feeling of being sure is what makes traders skip their stops. In
Jarvis, a trade is grounded in conviction when:

  1. the plan is complete before entry (Murphy's eight questions),
  2. the risk is defined, small and accepted in writing (Douglas; Hite and
     Kovner's 1%),
  3. the reason is stated, along with what would prove it wrong and what you
     see that the market doesn't (Steinhardt),
  4. the reason does not rest on a signal Jarvis has rejected, and the check
     says plainly when it rests on no proven edge at all,
  5. you are in a state to act (Douglas's error monitoring; Marcus's cut-back
     rule; Murphy's 'decide when the market is closed').

The check can only block or shrink a trade, never enlarge it:
size_multiplier is 0, 0.5 or 1. It places no orders and has no broker import.

Usage:
  python conviction_check.py TICKER --reason "..." --invalidation "..." \\
      [--variant "..."] [--signals insider_open_market_buy] [--feel calm] \\
      [--planned] [--bankroll 1500] [--profile balanced_swing] [--win-rate 0.4]
  python conviction_check.py --review        # last-20 process audit
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import trading_wisdom as tw

JOURNAL = Path.home() / ".conviction_journal.csv"

# Thresholds, each tied to a lesson in trading_wisdom.
RISK_PASS = 0.01            # wiz_one_percent_risk
RISK_HIGH = 0.02            # above this the warning gets louder
RR_BOOK = 3.0               # murphy_reward_to_risk
DEFAULT_MIN_RR = 2.0        # used when no profile is given
SECTOR_CAP = 0.40           # wiz_portfolio_correlation
STREAK_LEN = 5              # zone_random_distribution: streak we pre-warn about
STREAK_HORIZON = 20         # ... over the next 20 trades
MIN_TEXT = 12               # a "reason" shorter than this isn't a reason

FAIL_FEELINGS = {"revenge", "fomo", "tip", "euphoric", "desperate", "makeup"}
WARN_FEELINGS = {"fearful", "anxious", "bored", "tired", "rushed", "hopeful"}
OK_FEELINGS = {"calm", "neutral", "focused", "patient"}

BLOCKING_DETAILS = {"LATE_CHASE", "BAD_ENTRY", "STALE_DATA", "CIRCUIT_PAUSED",
                    "OPEN_RISK_BLOCKED", "WEAK_RR", "EARNINGS_RISK", "NO_SETUP"}


@dataclass
class Thesis:
    """What only the trader can supply. Written before the open, ideally."""
    reason: str = ""                      # why this trade, in one sentence
    invalidation: str = ""                # what would prove the idea wrong
    variant_view: str = ""                # what I see that the market doesn't
    signals: tuple[str, ...] = ()         # research-registry ids it relies on
    feelings: tuple[str, ...] = ()        # self-reported state
    planned_before_open: bool = False
    adding_to_position: bool = False
    position_avg_cost: float | None = None
    assumed_win_rate: float = 0.40        # Murphy: best futures traders ~40%


@dataclass
class Context:
    bankroll: float
    min_risk_reward: float = DEFAULT_MIN_RR
    current_price: float | None = None
    trade_sector: str | None = None
    sector_dollars: dict[str, float] = field(default_factory=dict)
    recent_results: tuple[float, ...] = ()   # P&L or R of recent closed trades, oldest first
    circuit_paused: bool = False
    registry_status: dict[str, str] = field(default_factory=dict)


@dataclass
class Check:
    id: str
    lesson_id: str
    status: str          # pass | warn | fail
    message: str


@dataclass
class ConvictionReport:
    ticker: str
    grade: str
    size_multiplier: float
    checks: list[Check]
    risk_fraction: float
    breakeven_win_rate: float | None
    streak_probability: float
    edge_note: str

    @property
    def fails(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warns(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]


def _g(obj, name, default=None):
    """Read a proposal field from a TradeProposal or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v          # NaN -> None


# --------------------------------------------------------------------------- #
# the individual checks
# --------------------------------------------------------------------------- #
def _check_verdict(p) -> Check:
    detail = _g(p, "verdict_detail", "") or ""
    verdict = _g(p, "verdict", "") or ""
    if detail in BLOCKING_DETAILS:
        return Check("proposal_verdict", "murphy_trade_with_trend", "fail",
                     f"Jarvis's own proposal says not now ({detail}).")
    if verdict != "PROPOSE":
        return Check("proposal_verdict", "wiz_patience", "fail",
                     f"Proposal verdict is {verdict or 'missing'}, not PROPOSE: "
                     "watchlist only.")
    return Check("proposal_verdict", "wiz_patience", "pass",
                 f"Proposal verdict PROPOSE ({detail or 'no detail'}).")


def _check_plan(p) -> Check:
    entry = _g(p, "entry_zone") or ()
    missing = []
    if not entry or not all(_num(x) for x in entry):
        missing.append("entry zone")
    if not _num(_g(p, "stop")):
        missing.append("stop")
    if not (_num(_g(p, "target1")) or _g(p, "trailing_stop_rule")):
        missing.append("profit target or trailing rule")
    if not _num(_g(p, "time_stop_days")):
        missing.append("time stop")
    if not _num(_g(p, "shares")):
        missing.append("size")
    if not _num(_g(p, "max_dollar_risk")):
        missing.append("dollar risk")
    if missing:
        return Check("plan_complete", "murphy_eight_questions", "fail",
                     "Plan incomplete: no " + ", ".join(missing) + ".")
    return Check("plan_complete", "murphy_eight_questions", "pass",
                 "Entry, stop, target, time stop, size and dollar risk all set.")


def _check_geometry(p) -> Check:
    direction = (_g(p, "direction", "long") or "long").lower()
    entry = [_num(x) for x in (_g(p, "entry_zone") or ())]
    stop, target = _num(_g(p, "stop")), _num(_g(p, "target1"))
    if not entry or None in entry or stop is None:
        return Check("stop_geometry", "zone_predefine_risk", "fail",
                     "Can't verify the stop against the entry.")
    lo, hi = min(entry), max(entry)
    if direction == "long":
        ok = stop < lo and (target is None or target > hi)
    else:
        ok = stop > hi and (target is None or target < lo)
    if not ok:
        return Check("stop_geometry", "zone_predefine_risk", "fail",
                     f"Stop {stop} / target {target} are on the wrong side of "
                     f"the {direction} entry {lo}-{hi}.")
    return Check("stop_geometry", "zone_predefine_risk", "pass",
                 f"Stop {stop} is below entry and the target is above it."
                 if direction == "long" else
                 f"Stop {stop} is above entry and the target is below it.")


def _check_risk(p, ctx: Context) -> tuple[Check, float]:
    risk = _num(_g(p, "max_dollar_risk")) or 0.0
    frac = risk / ctx.bankroll if ctx.bankroll > 0 else float("inf")
    dd10 = tw.drawdown_after_losses(min(frac, 1.0), 10)
    msg = (f"Risk ${risk:,.2f} = {frac:.2%} of ${ctx.bankroll:,.2f}; "
           f"10 straight stop-outs at this size would cost {dd10:.1%}.")
    if frac <= RISK_PASS:
        return Check("risk_per_trade", "wiz_one_percent_risk", "pass", msg), frac
    if frac <= RISK_HIGH:
        return Check("risk_per_trade", "wiz_one_percent_risk", "warn",
                     msg + " Above Hite/Kovner's 1%."), frac
    return Check("risk_per_trade", "wiz_risk_sets_volatility", "warn",
                 msg + " More than twice the 1% norm: only if this is the "
                 "sandbox and you chose that on purpose."), frac


def _check_rr(p, ctx: Context) -> tuple[Check, float | None]:
    rr = _num(_g(p, "risk_reward"))
    if rr is None or rr <= 0:
        return Check("reward_to_risk", "murphy_reward_to_risk", "fail",
                     "No reward-to-risk ratio."), None
    be = tw.breakeven_win_rate(rr)
    msg = f"R:R {rr:.2f}: break-even win rate {be:.0%} before costs."
    if rr >= RR_BOOK:
        return Check("reward_to_risk", "murphy_reward_to_risk", "pass", msg), be
    if rr >= ctx.min_risk_reward:
        return Check("reward_to_risk", "murphy_reward_to_risk", "warn",
                     msg + f" Below Murphy's 3:1 yardstick."), be
    return Check("reward_to_risk", "murphy_reward_to_risk", "fail",
                 msg + f" Below the profile minimum {ctx.min_risk_reward}."), be


def _check_thesis(t: Thesis) -> list[Check]:
    out = []
    if len(t.reason.strip()) < MIN_TEXT:
        out.append(Check("reason_written", "zone_edge_is_probability", "fail",
                         "No reason written. 'It looks good' is not a reason."))
    else:
        out.append(Check("reason_written", "zone_edge_is_probability", "pass",
                         "Reason: " + t.reason.strip()))
    if len(t.invalidation.strip()) < MIN_TEXT:
        out.append(Check("invalidation_written", "zone_accept_the_risk", "fail",
                         "No invalidation written: you haven't said what would "
                         "prove you wrong, so the risk isn't accepted."))
    else:
        out.append(Check("invalidation_written", "zone_accept_the_risk", "pass",
                         "Wrong if: " + t.invalidation.strip()))
    if len(t.variant_view.strip()) < MIN_TEXT:
        out.append(Check("variant_view", "wiz_variant_perception", "warn",
                         "No variant view: if you can't say what you see that "
                         "the market doesn't, assume it's already in the price."))
    else:
        out.append(Check("variant_view", "wiz_variant_perception", "pass",
                         "Variant view: " + t.variant_view.strip()))
    return out


def _check_evidence(t: Thesis, ctx: Context) -> tuple[Check, str]:
    statuses = {s: ctx.registry_status.get(s, "unknown") for s in t.signals}
    rejected = [s for s, st in statuses.items() if st in ("rejected", "archive")]
    adopted = [s for s, st in statuses.items() if st == "adopted"]
    if rejected:
        return (Check("evidence", "zone_edge_is_probability", "fail",
                      "The reason relies on a signal Jarvis rejected: "
                      + ", ".join(rejected) + "."),
                "Built on a rejected signal.")
    if adopted:
        note = ("Rests on an adopted signal (" + ", ".join(adopted) + "): "
                "conviction from evidence, sized by the risk budget.")
        return Check("evidence", "zone_edge_is_probability", "pass", note), note
    shown = ", ".join(f"{s}={st}" for s, st in statuses.items()) or "none named"
    note = ("Grounded in process, not in a proven edge. No signal behind this "
            f"trade has passed the gate ({shown}). Treat it as a disciplined "
            "bet: small, planned, and logged.")
    return Check("evidence", "wiz_survivorship", "warn", note), note


def _check_regime(p) -> Check:
    bias = (_g(p, "market_bias", "") or "").lower()
    direction = (_g(p, "direction", "long") or "long").lower()
    against = (direction == "long" and any(w in bias for w in ("bear", "risk-off", "risk_off"))) or \
              (direction == "short" and "bull" in bias)
    if against:
        return Check("trend_alignment", "murphy_long_to_short", "warn",
                     f"{direction} trade against a {bias} regime: work from the "
                     "long term down, and this fights the larger trend.")
    return Check("trend_alignment", "murphy_long_to_short", "pass",
                 f"{direction} trade, regime {bias or 'unknown'}.")


def _check_adding(t: Thesis, ctx: Context, p) -> Check | None:
    if not t.adding_to_position:
        return None
    price = ctx.current_price or (_num((_g(p, "entry_zone") or (None,))[-1]))
    cost = t.position_avg_cost
    if price is None or cost is None:
        return Check("no_averaging_down", "murphy_pyramiding", "warn",
                     "Adding to a position: give the average cost so this can "
                     "be checked against averaging down.")
    if price < cost:
        return Check("no_averaging_down", "murphy_pyramiding", "fail",
                     f"Adding at {price} below your average cost {cost}: that is "
                     "averaging down. Add only to winners.")
    return Check("no_averaging_down", "murphy_pyramiding", "pass",
                 f"Adding to a winner ({price} > cost {cost}): make this layer "
                 "smaller than the last and raise the stop.")


def _check_concentration(p, ctx: Context) -> Check | None:
    if not ctx.trade_sector:
        return None
    after = ctx.sector_dollars.get(ctx.trade_sector, 0.0) + (_num(_g(p, "position_dollars")) or 0.0)
    share = after / ctx.bankroll if ctx.bankroll > 0 else 0.0
    if share > SECTOR_CAP:
        return Check("sector_concentration", "wiz_portfolio_correlation", "warn",
                     f"{ctx.trade_sector} would be {share:.0%} of the book after "
                     "this trade: correlated positions are one bet.")
    return Check("sector_concentration", "wiz_portfolio_correlation", "pass",
                 f"{ctx.trade_sector} at {share:.0%} of the book after this trade.")


def _check_state(t: Thesis, ctx: Context) -> list[Check]:
    out = []
    if ctx.circuit_paused:
        out.append(Check("circuit_breaker", "wiz_cut_back_when_losing", "fail",
                         "Circuit breaker is paused: no new trades."))
    recent = list(ctx.recent_results)[-3:]
    if len(recent) == 3 and all(r < 0 for r in recent):
        out.append(Check("losing_streak", "wiz_cut_back_when_losing", "warn",
                         "Last three trades lost: cut size or stand aside; "
                         "don't trade bigger to win it back."))
    elif len(recent) == 3 and all(r > 0 for r in recent):
        out.append(Check("winning_streak", "murphy_size_after_streaks", "warn",
                         "Last three trades won: the worst time to size up. "
                         "Keep the normal risk."))
    feelings = {f.strip().lower() for f in t.feelings if f.strip()}
    bad, shaky = feelings & FAIL_FEELINGS, feelings & WARN_FEELINGS
    if bad:
        out.append(Check("emotional_state", "zone_monitor_your_errors", "fail",
                         "State: " + ", ".join(sorted(bad)) + ". These are the "
                         "states that produce errors. Not today."))
    elif shaky:
        out.append(Check("emotional_state", "zone_monitor_your_errors", "warn",
                         "State: " + ", ".join(sorted(shaky)) + ". Size down or "
                         "wait."))
    elif not feelings:
        out.append(Check("emotional_state", "zone_monitor_your_errors", "warn",
                         "State not named. Name it (calm / fomo / revenge / ...)."))
    else:
        out.append(Check("emotional_state", "zone_monitor_your_errors", "pass",
                         "State: " + ", ".join(sorted(feelings)) + "."))
    if not t.planned_before_open:
        out.append(Check("planned_in_advance", "murphy_decide_away", "warn",
                         "Plan wasn't written before the open: decisions made "
                         "while watching prices are the reactive ones."))
    else:
        out.append(Check("planned_in_advance", "murphy_decide_away", "pass",
                         "Plan written before the open."))
    return out


def _check_data(p) -> Check:
    if _g(p, "data_fresh", True) is False:
        return Check("data_fresh", "zone_anything_can_happen", "fail",
                     "Data is stale: research only.")
    return Check("data_fresh", "zone_anything_can_happen", "pass", "Data fresh.")


# --------------------------------------------------------------------------- #
# the report
# --------------------------------------------------------------------------- #
def check(proposal, thesis: Thesis, ctx: Context) -> ConvictionReport:
    direction = (_g(proposal, "direction", "long") or "long").lower()
    is_trade = direction in ("long", "short")   # avoid/watch: verdict already vetoes
    checks: list[Check] = [_check_verdict(proposal), _check_plan(proposal)]
    if is_trade:
        checks.append(_check_geometry(proposal))
    checks.append(_check_data(proposal))
    risk_check, frac = _check_risk(proposal, ctx)
    rr_check, be = _check_rr(proposal, ctx)
    if (_num(_g(proposal, "max_dollar_risk")) or 0.0) > 0:
        checks.append(risk_check)               # $0 risk is already a plan failure
    checks.append(rr_check)
    checks += _check_thesis(thesis)
    ev_check, edge_note = _check_evidence(thesis, ctx)
    checks.append(ev_check)
    if is_trade:
        checks.append(_check_regime(proposal))
    checks += [c for c in (_check_adding(thesis, ctx, proposal),
                           _check_concentration(proposal, ctx)) if c]
    checks += _check_state(thesis, ctx)

    n_fail = sum(c.status == "fail" for c in checks)
    # The evidence warning is the standing caveat, not a fault of this trade.
    n_warn = sum(c.status == "warn" and c.id != "evidence" for c in checks)
    if n_fail:
        grade, mult = "NOT GROUNDED: do not take it", 0.0
    elif n_warn >= 3:
        grade, mult = "SHAKY: fix the warnings or take it at half size", 0.5
    else:
        grade, mult = "GROUNDED", 1.0

    streak = tw.losing_streak_probability(
        thesis.assumed_win_rate, STREAK_HORIZON, STREAK_LEN)
    return ConvictionReport(ticker=_g(proposal, "ticker", "?"), grade=grade,
                            size_multiplier=mult, checks=checks,
                            risk_fraction=frac, breakeven_win_rate=be,
                            streak_probability=streak, edge_note=edge_note)


ICON = {"pass": "✓", "warn": "!", "fail": "✗"}


def format_report(r: ConvictionReport, proposal=None) -> str:
    L = ["=" * 68, f"  CONVICTION CHECK — {r.ticker}", f"  >> {r.grade}",
         f"     size multiplier {r.size_multiplier:g} (this check can only "
         "shrink a trade)", "=" * 68]
    for c in r.checks:
        lesson = tw.get(c.lesson_id)
        L.append(f"  {ICON[c.status]} {c.message}")
        if c.status != "pass":
            L.append(f"      ← {lesson.title} ({lesson.source}, {lesson.where})")
    L.append("")
    L.append("  Rehearse it before you take it:")
    risk = _num(_g(proposal, "max_dollar_risk")) if proposal is not None else None
    if risk:
        L.append(f"    · If the stop hits you lose ${risk:,.2f}. Accept that now "
                 "or don't enter.")
    L.append(f"    · At your assumed win rate, a run of {STREAK_LEN} straight "
             f"losses in the next {STREAK_HORIZON} trades has probability "
             f"{r.streak_probability:.0%}. Expect it.")
    if r.breakeven_win_rate is not None:
        L.append(f"    · This R:R breaks even at a {r.breakeven_win_rate:.0%} win "
                 "rate. Your win rate has to beat that after costs.")
    L.append(f"    · {r.edge_note}")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# journal: Douglas's sample of 20, used as a discipline audit
# --------------------------------------------------------------------------- #
JOURNAL_FIELDS = ["ts", "ticker", "grade", "size_multiplier", "fails", "warns",
                  "reason", "invalidation"]


def journal(r: ConvictionReport, thesis: Thesis, path: Path = JOURNAL) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=JOURNAL_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"ts": datetime.now().isoformat(timespec="seconds"),
                    "ticker": r.ticker, "grade": r.grade.split(":")[0],
                    "size_multiplier": r.size_multiplier,
                    "fails": ";".join(c.id for c in r.fails),
                    "warns": ";".join(c.id for c in r.warns),
                    "reason": thesis.reason, "invalidation": thesis.invalidation})


def review(path: Path = JOURNAL, last: int = 20) -> str:
    """Process audit over the last `last` checks. Measures discipline, not edge."""
    if not path.exists():
        return "No conviction checks logged yet."
    with path.open() as f:
        rows = list(csv.DictReader(f))[-last:]
    if not rows:
        return "No conviction checks logged yet."
    n = len(rows)
    grounded = sum(r["grade"] == "GROUNDED" for r in rows)
    counts: dict[str, int] = {}
    for r in rows:
        for cid in filter(None, (r["fails"] + ";" + r["warns"]).split(";")):
            counts[cid] = counts.get(cid, 0) + 1
    lo, hi = tw.win_rate_interval(grounded, n)
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    lines = [f"Last {n} conviction checks: {grounded} grounded ({grounded / n:.0%}; "
             f"95% interval {lo:.0%}-{hi:.0%}).",
             "Most frequent problems: " + (", ".join(f"{k} ×{v}" for k, v in top)
                                           or "none") + ".",
             "This measures whether you follow the process. It says nothing "
             "about whether the trades have an edge."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI: builds the live proposal through the existing trade_proposal path
# --------------------------------------------------------------------------- #
def _parse(argv: list[str]) -> dict:
    import argparse
    ap = argparse.ArgumentParser(prog="conviction_check.py")
    ap.add_argument("ticker", nargs="?")
    ap.add_argument("--reason", default="")
    ap.add_argument("--invalidation", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--signals", nargs="*", default=[])
    ap.add_argument("--feel", nargs="*", default=[])
    ap.add_argument("--planned", action="store_true")
    ap.add_argument("--adding", type=float, default=None, metavar="AVG_COST",
                    help="you already hold it; your average cost")
    ap.add_argument("--bankroll", type=float, default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--win-rate", type=float, default=0.40)
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--no-journal", action="store_true")
    return vars(ap.parse_args(argv))


def main(argv: list[str]) -> int:
    a = _parse(argv)
    if a["review"]:
        print(review())
        return 0
    if not a["ticker"]:
        print("Give a TICKER, or --review. See --help.")
        return 2

    import research_governance as rg
    import swing_config as scfg
    import swing_scanner as sc
    import trade_proposal as tp

    profile = scfg.SWING_PROFILES.get(a["profile"]) if a["profile"] else None
    bankroll = a["bankroll"] or tp.live_bankroll()
    cands, bias = sc.scan(watchlist=[a["ticker"].upper()], with_catalysts=1)
    if not cands:
        print(f"No usable data for {a['ticker']}.")
        return 1
    ors, cs = tp.assemble_gates(bankroll, profile, bias.bias)
    prop = tp.build_proposal(cands[0], bankroll=bankroll, profile=profile,
                             market_bias_label=bias.bias,
                             open_risk_state=ors, circuit_state=cs)
    active = profile or scfg.SWING_PROFILES[scfg.ACTIVE_SWING_PROFILE]
    thesis = Thesis(reason=a["reason"], invalidation=a["invalidation"],
                    variant_view=a["variant"], signals=tuple(a["signals"]),
                    feelings=tuple(a["feel"]), planned_before_open=a["planned"],
                    adding_to_position=a["adding"] is not None,
                    position_avg_cost=a["adding"], assumed_win_rate=a["win_rate"])
    ctx = Context(bankroll=bankroll, min_risk_reward=active.min_risk_reward,
                  current_price=getattr(cands[0], "last", None),
                  circuit_paused=bool(getattr(cs, "paused", False)),
                  registry_status={s: rg.status_of(s) for s in thesis.signals})
    print(tp.format_proposal(prop))
    print()
    report = check(prop, thesis, ctx)
    print(format_report(report, prop))
    if not a["no_journal"]:
        journal(report, thesis)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
