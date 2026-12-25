"""Tests for research_queue (DORADO block calculator) + its governance hook.
Pure, no network; every write goes to tmp_path, never ~/.research_queue.json."""

import math

import numpy as np
import pytest
from scipy.stats import norm

import research_governance as rg
import research_queue as rq


def _single(rho, prior=0.10):
    return rq._Model({"x": rq.Block("x", prior_pos=prior)}, {"x": (0, 0)},
                     rq.QueueConfig(rho_within=rho, rho_across=0.0))


def _queue(hyps, blocks=("a", "b"), **cfg):
    return rq.Queue(rq.QueueConfig(**cfg), {n: rq.Block(n) for n in blocks},
                    [rq.Hypothesis(*h) for h in hyps])


def _by_block(q):
    return {r.block: r for r in rq.analyze(q, sensitivity=())}


# --- the copula math --------------------------------------------------------- #
def test_no_evidence_returns_prior():
    for p in (0.05, 0.10, 0.30):
        assert _single(0.4, p).pos("x", 0, 0) == pytest.approx(p, abs=1e-4)


def test_matches_paper_figure2_conditional_pos():
    # paper: p(9,9) ~0.70 at rho=.3 and ~0.87 at rho=.6 (read off simulated fig.)
    assert _single(0.3).pos("x", 9, 9) == pytest.approx(0.70, abs=0.03)
    assert _single(0.6).pos("x", 9, 9) == pytest.approx(0.87, abs=0.03)


def test_matches_monte_carlo():
    rng = np.random.default_rng(0)
    F = rng.standard_normal(2_000_000)
    t, rho = norm.ppf(0.9), 0.5
    q = norm.cdf((np.sqrt(rho) * F - t) / np.sqrt(1 - rho))
    mc_after_3_fails = ((1 - q) ** 3 * q).mean() / ((1 - q) ** 3).mean()
    mc_after_1_win = (q ** 2).mean() / q.mean()
    m = _single(rho)
    assert m.pos("x", 0, 3) == pytest.approx(mc_after_3_fails, abs=0.002)
    assert m.pos("x", 1, 1) == pytest.approx(mc_after_1_win, abs=0.003)


def test_failures_lower_and_success_raises_pos_more_with_correlation():
    lo, hi = _single(0.1), _single(0.5)
    assert hi.pos("x", 0, 4) < lo.pos("x", 0, 4) < 0.10
    assert hi.pos("x", 1, 1) > lo.pos("x", 1, 1) > 0.10


def test_independent_projects_carry_no_information():
    m = rq._Model({"x": rq.Block("x")}, {"x": (0, 0)},
                  rq.QueueConfig(rho_within=0.0, rho_across=0.0))
    assert m.pos("x", 0, 5) == pytest.approx(0.10, abs=1e-4)


def test_bad_correlation_config_rejected():
    with pytest.raises(ValueError):
        rq.analyze(_queue([], rho_within=0.1, rho_across=0.3))
    with pytest.raises(ValueError):
        rq.analyze(_queue([], rho_within=1.0, rho_across=0.0))


# --- cross-block contagion --------------------------------------------------- #
def test_failures_in_other_block_lower_this_block():
    q = _queue([("f1", "a", "failure"), ("f2", "a", "failure"), ("f3", "a", "failure")])
    r = _by_block(q)["b"]
    assert r.tested == 0
    assert r.pos_now < r.pos_own_only == pytest.approx(0.10, abs=1e-4)


def test_no_cross_block_effect_when_rho_across_zero():
    q = _queue([("f1", "a", "failure"), ("f2", "a", "failure")], rho_across=0.0)
    assert _by_block(q)["b"].pos_now == pytest.approx(0.10, abs=1e-4)


def test_pending_and_inconclusive_do_not_update():
    q = _queue([("p", "a", "pending"), ("i", "a", "inconclusive")])
    r = _by_block(q)["a"]
    assert (r.tested, r.successes) == (0, 0)
    assert r.pos_now == pytest.approx(0.10, abs=1e-4)
    assert r.pending == ["p"] and not r.hypothetical and r.horizon == 1


# --- the decision ------------------------------------------------------------ #
def test_abandons_block_after_correlated_failures_at_modest_payoff():
    q = _queue([(f"f{i}", "a", "failure") for i in range(5)], rho_within=0.5)
    q.blocks["a"].payoff_cost_ratio = 10
    r = _by_block(q)["a"]
    assert r.verdict == "ABANDON BLOCK" and r.value == 0.0
    assert r.breakeven_ratio > 10


def test_option_value_can_justify_a_negative_ev_test():
    # R=9 at p=.10 -> next test EV is -0.1, but a success would unlock the block
    q = _queue([], rho_within=0.6)
    q.blocks["a"].payoff_cost_ratio = 9
    r = _by_block(q)["a"]
    assert r.myopic_ev < 0 < r.value
    assert r.verdict == "TEST NEXT (for information only)"
    assert r.info_value > 0


def test_value_monotone_in_payoff_and_breakeven_is_the_flip_point():
    q = _queue([(f"f{i}", "a", "failure") for i in range(3)])
    r = _by_block(q)["a"]
    be = r.breakeven_ratio
    m = rq._Model(q.blocks, rq._counts(q), q.config)
    pos_fn = lambda k, mm: m.pos("a", k, mm)
    assert rq._block_value(pos_fn, 0, 3, r.horizon, be * 1.02, 1.0) > 0
    assert rq._block_value(pos_fn, 0, 3, r.horizon, be * 0.98, 1.0) == 0
    vals = [rq._block_value(pos_fn, 0, 3, 3, R, 1.0) for R in (5, 10, 20, 40)]
    assert vals == sorted(vals)


def test_sequential_value_beats_myopic_sum():
    # DORADO's core claim: learning makes the block worth more than its next test
    q = _queue([("w", "a", "success")], rho_within=0.5)
    r = _by_block(q)["a"]
    assert r.value > max(0.0, r.myopic_ev)


# --- seed + persistence ------------------------------------------------------ #
def test_default_queue_reflects_ledger():
    r = _by_block(rq.default_queue())
    assert r["free_event_data"].tested == 3 and r["free_event_data"].successes == 0
    assert r["exits_sizing"].successes == 1            # GRACE
    assert r["pit_fundamentals"].pending[0] == "eps_revision_momentum"
    # failed blocks sit below prior; the block with an edge sits above it
    assert r["technical_entry"].pos_now < 0.10 < r["exits_sizing"].pos_now


def test_save_load_roundtrip_and_record(tmp_path):
    p = tmp_path / "q.json"
    rq.save_queue(rq.default_queue(), p)
    q = rq.record_outcome("eps_revision_momentum", "pit_fundamentals", "failure",
                          note="tested", path=p)
    h = [h for h in q.hypotheses if h.hid == "eps_revision_momentum"][0]
    assert h.outcome == "failure" and h.note == "tested"
    q2 = rq.record_outcome("new_idea", "brand_new_block", "pending", path=p)
    assert "brand_new_block" in q2.blocks
    assert rq.load_queue(p).hypotheses[-1].hid == "new_idea"
    with pytest.raises(ValueError):
        rq.record_outcome("x", "a", "maybe", path=p)


def test_report_states_assumptions_and_scope():
    q = rq.default_queue()
    txt = rq.format_report(q, rq.analyze(q, sensitivity=(0.4,)))
    assert "declared, not estimated" in txt
    assert "never position size" in txt
    assert "research_governance" in txt


# --- governance hook --------------------------------------------------------- #
def test_governance_register_records_watchlist_as_failure(tmp_path):
    spec, res = rg.insider_spec_result()
    qp = tmp_path / "q.json"
    rq.save_queue(rq.Queue(blocks={"free_event_data": rq.Block("free_event_data")}), qp)
    v = rg.register(spec, res, path=tmp_path / "reg.json",
                    block="free_event_data", queue_path=qp)
    assert v.status == "watchlist"
    h = rq.load_queue(qp).hypotheses[0]
    assert (h.hid, h.outcome) == ("insider_open_market_buy", "failure")


def test_governance_register_without_block_leaves_queue_alone(tmp_path):
    spec, res = rg.insider_spec_result()
    qp = tmp_path / "q.json"
    rg.register(spec, res, path=tmp_path / "reg.json")
    assert not qp.exists()


def test_queue_never_touches_execution():
    src = open(rq.__file__).read()
    for banned in ("place_", "order", "TradeClient", "robinhood", "webull"):
        assert banned not in src
