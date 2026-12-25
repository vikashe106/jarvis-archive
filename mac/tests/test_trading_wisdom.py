"""Tests for the trading-wisdom knowledge bank and the conviction check."""

import math

import pytest

import conviction_check as cc
import trading_wisdom as tw


# ------------------------------------------------------------- knowledge bank
def test_every_lesson_is_well_formed():
    ids = [lesson.id for lesson in tw.LESSONS]
    assert len(ids) == len(set(ids))
    for lesson in tw.LESSONS:
        assert lesson.principle and lesson.why and lesson.jarvis
        assert lesson.evidence in tw.EVIDENCE_LABELS
    assert {lesson.source for lesson in tw.LESSONS} == set(tw.SOURCES)


def test_contradicted_and_untested_lessons_explain_themselves():
    for lesson in tw.by_evidence("contradicted"):
        assert lesson.evidence_note or "not" in lesson.jarvis.lower()
    assert tw.research_hypotheses(), "the bank should surface testable claims"


def test_every_check_cites_a_real_lesson():
    proposal, thesis, ctx = _good()
    report = cc.check(proposal, thesis, ctx)
    for c in report.checks:
        tw.get(c.lesson_id)          # raises KeyError if the citation is wrong


def test_losing_streak_probability_matches_brute_force():
    import itertools
    p, n, k = 0.4, 10, 3
    total = 0.0
    for seq in itertools.product((0, 1), repeat=n):   # 1 = win
        run = best = 0
        for win in seq:
            run = 0 if win else run + 1
            best = max(best, run)
        if best >= k:
            total += math.prod(p if w else 1 - p for w in seq)
    assert tw.losing_streak_probability(p, n, k) == pytest.approx(total)


def test_streak_edges():
    assert tw.losing_streak_probability(0.4, 3, 5) == 0.0
    assert tw.losing_streak_probability(0.0, 5, 5) == pytest.approx(1.0)
    assert tw.losing_streak_probability(1.0, 50, 1) == pytest.approx(0.0)


def test_breakeven_and_interval_and_drawdown():
    assert tw.breakeven_win_rate(3.0) == pytest.approx(0.25)
    assert tw.breakeven_win_rate(2.0, cost_r=0.1) == pytest.approx(1.1 / 3)
    lo, hi = tw.win_rate_interval(10, 20)
    assert lo == pytest.approx(0.299, abs=0.002) and hi == pytest.approx(0.701, abs=0.002)
    assert tw.drawdown_after_losses(0.01, 10) == pytest.approx(0.0956, abs=1e-4)


# ------------------------------------------------------------ conviction check
def _good():
    proposal = dict(ticker="ABC", verdict="PROPOSE", verdict_detail="GOOD_SETUP",
                    direction="long", market_bias="bullish",
                    entry_zone=(99.0, 101.0), stop=95.0, target1=113.0,
                    target2=120.0, trailing_stop_rule="2 ATR", time_stop_days=10,
                    risk_reward=3.0, shares=2.0, position_dollars=200.0,
                    max_dollar_risk=12.0, do_not_buy_above=102.0, data_fresh=True)
    thesis = cc.Thesis(reason="Pullback to the 20-day in a leading sector",
                       invalidation="A daily close below 95, the base low",
                       variant_view="Market prices a guide-down that the backlog contradicts",
                       feelings=("calm",), planned_before_open=True)
    ctx = cc.Context(bankroll=1500.0, min_risk_reward=2.0)
    return proposal, thesis, ctx


def test_a_complete_plan_is_grounded_but_never_claims_an_edge():
    report = cc.check(*_good())
    assert report.grade == "GROUNDED"
    assert report.size_multiplier == 1.0
    ev = next(c for c in report.checks if c.id == "evidence")
    assert ev.status == "warn" and "not in a proven edge" in ev.message


def test_size_multiplier_never_exceeds_one():
    p, t, ctx = _good()
    ctx.registry_status = {"sig": "adopted"}
    t.signals = ("sig",)
    assert cc.check(p, t, ctx).size_multiplier <= 1.0


@pytest.mark.parametrize("mutate,check_id", [
    (lambda p, t, c: p.update(stop=None), "plan_complete"),
    (lambda p, t, c: p.update(stop=105.0), "stop_geometry"),
    (lambda p, t, c: p.update(verdict_detail="LATE_CHASE"), "proposal_verdict"),
    (lambda p, t, c: p.update(verdict="WATCH", verdict_detail=""), "proposal_verdict"),
    (lambda p, t, c: p.update(risk_reward=1.5), "reward_to_risk"),
    (lambda p, t, c: p.update(data_fresh=False), "data_fresh"),
    (lambda p, t, c: setattr(t, "invalidation", ""), "invalidation_written"),
    (lambda p, t, c: setattr(t, "reason", "looks good"), "reason_written"),
    (lambda p, t, c: setattr(t, "feelings", ("fomo",)), "emotional_state"),
    (lambda p, t, c: setattr(c, "circuit_paused", True), "circuit_breaker"),
])
def test_each_rule_can_veto(mutate, check_id):
    p, t, ctx = _good()
    mutate(p, t, ctx)
    report = cc.check(p, t, ctx)
    assert report.size_multiplier == 0.0
    assert check_id in {c.id for c in report.fails}


def test_relying_on_a_rejected_signal_fails():
    p, t, ctx = _good()
    t.signals = ("pead",)
    ctx.registry_status = {"pead": "rejected"}
    assert "evidence" in {c.id for c in cc.check(p, t, ctx).fails}


def test_averaging_down_fails_and_adding_to_a_winner_passes():
    p, t, ctx = _good()
    t.adding_to_position, t.position_avg_cost = True, 110.0
    ctx.current_price = 100.0
    assert "no_averaging_down" in {c.id for c in cc.check(p, t, ctx).fails}
    t.position_avg_cost = 90.0
    report = cc.check(p, t, ctx)
    assert next(c for c in report.checks if c.id == "no_averaging_down").status == "pass"


def test_warnings_accumulate_to_half_size():
    p, t, ctx = _good()
    p.update(risk_reward=2.5, max_dollar_risk=25.0)     # below 3:1; 1.7% risk
    t.planned_before_open = False
    report = cc.check(p, t, ctx)
    assert report.grade.startswith("SHAKY") and report.size_multiplier == 0.5


def test_concentration_and_streak_warnings():
    p, t, ctx = _good()
    ctx.trade_sector, ctx.sector_dollars = "Semiconductors", {"Semiconductors": 500.0}
    ctx.recent_results = (-1.0, -0.5, -1.0)
    warns = {c.id for c in cc.check(p, t, ctx).warns}
    assert {"sector_concentration", "losing_streak"} <= warns


def test_report_formats_and_journal_round_trips(tmp_path):
    p, t, ctx = _good()
    report = cc.check(p, t, ctx)
    text = cc.format_report(report, p)
    assert "CONVICTION CHECK — ABC" in text and "$12.00" in text
    path = tmp_path / "journal.csv"
    cc.journal(report, t, path)
    cc.journal(cc.check({**p, "stop": None}, t, ctx), t, path)
    summary = cc.review(path)
    assert "Last 2 conviction checks: 1 grounded" in summary
    assert "plan_complete" in summary


def test_module_cannot_place_orders():
    import inspect
    src = inspect.getsource(cc) + inspect.getsource(tw)
    for banned in ("place_equity_order", "place_order", "robinhood", "webull"):
        assert banned not in src.lower()


def test_a_non_trade_direction_skips_trade_only_checks():
    p, t, ctx = _good()
    p.update(direction="avoid", verdict="NO-TRADE", verdict_detail="NO_SETUP",
             shares=0.0, max_dollar_risk=0.0)
    ids = {c.id for c in cc.check(p, t, ctx).checks}
    assert "stop_geometry" not in ids and "trend_alignment" not in ids
    assert "risk_per_trade" not in ids and "proposal_verdict" in ids


def test_signal_lab_verdicts_are_recorded():
    for lid in ("murphy_confirmation", "murphy_trend_filter"):
        lesson = tw.get(lid)
        assert lesson.evidence == "tested_failed" and "OOS" in lesson.evidence_note
    assert {l.id for l in tw.research_hypotheses()} == {
        "wiz_news_reaction", "murphy_contrary_extremes"}
