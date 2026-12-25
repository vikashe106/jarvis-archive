"""Two-group signal-lab specs against synthetic worlds whose answer is known.

A planted difference must show up in the predicted direction and clear the
bootstrap; pure noise must fail the gate; the cache importer must recover
splits, dividends and raw volume; and a comparison must go through the same
lock, ledger and weekly cap as every other lab spec.
"""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from jarvis.research.hypothesis_registry import HypothesisRegistry
from jarvis.research.ledger import ResearchLedger
from jarvis.research.signal_lab.cache_import import CacheImportError, cache_rows_to_frame
from jarvis.research.signal_lab.compare import (
    ComparisonCosts,
    evaluate_comparison,
    load_lab_spec,
    month_bootstrap,
    nw_difference,
    parse_comparison,
    wilder_adx,
    wisdom_mark,
)
from jarvis.research.signal_lab.runner import (
    LabError,
    LabPaths,
    find_registration,
    nightly,
    register,
    run_spec,
)
from jarvis.research.signal_lab.spec import SpecError
from jarvis.storage.bars import SCHEMA_COLUMNS, BarRepository

REPO = Path(__file__).resolve().parents[2]
NOW = dt.datetime(2026, 12, 9, 23, 0, tzinfo=dt.UTC)


def _frame(dates: pd.DatetimeIndex, closes: np.ndarray, volume: float,
           rng: np.random.Generator) -> pd.DataFrame:
    opens = np.r_[closes[0], closes[:-1]] * np.exp(rng.normal(0, 0.002, dates.size))
    return pd.DataFrame({
        "date": [d.date() for d in dates],
        "open": opens,
        "high": np.maximum(opens, closes) * 1.01,
        "low": np.minimum(opens, closes) * 0.99,
        "close": closes,
        "volume": np.full(dates.size, volume),
        "div_cash": np.zeros(dates.size),
        "split_factor": np.ones(dates.size),
    })[SCHEMA_COLUMNS]


def _paths(tmp_path: Path) -> LabPaths:
    data_root = tmp_path / "data"
    return LabPaths(specs_dir=tmp_path / "specs", registry=tmp_path / "registry.jsonl",
                    ledger=tmp_path / "ledger.jsonl", bars_root=data_root / "historical",
                    data_root=data_root, reports_dir=data_root / "reports")


# -- market timing -----------------------------------------------------------------


def market_world(tmp_path: Path, *, planted_bps_per_day: float, seed: int = 5) -> LabPaths:
    """SPY and IWM; after a divergence day SPY drifts by the planted amount."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2009-06-01", "2018-12-31")
    n = dates.size
    iwm = 100 * np.exp(np.cumsum(rng.normal(0.0, 0.012, n)))
    shocks = rng.normal(0.0004, 0.008, n)
    spy = np.empty(n)
    spy[0] = 200.0
    drift = np.zeros(n + 25)
    for t in range(1, n):
        spy[t] = spy[t - 1] * np.exp(shocks[t] + drift[t])
        if t >= 20:
            at_high = spy[t] >= spy[t - 19: t + 1].max()
            iwm_down = iwm[t] / iwm[t - 20] - 1.0 <= 0
            if at_high and iwm_down:
                drift[t + 1: t + 21] += planted_bps_per_day / 1e4 / 1.0
    paths = _paths(tmp_path)
    repo = BarRepository(paths.bars_root)
    repo.write("SPY", _frame(dates, spy, 8e7, rng))
    repo.write("IWM", _frame(dates, iwm, 3e7, rng))
    return paths


def market_spec(**overrides) -> dict:
    spec = yaml.safe_load((REPO / "hypotheses/SL-murphy-breadth-confirmation.yaml")
                          .read_text(encoding="utf-8"))
    spec["id"] = "SL-test-breadth"
    spec["periods"] = {"discovery": {"start": dt.date(2010, 1, 4), "end": dt.date(2015, 12, 31)},
                       "out_of_sample": {"start": dt.date(2016, 1, 4),
                                         "end": dt.date(2018, 10, 31)}}
    spec["tests"] = {**spec["tests"], "bootstrap_resamples": 1000, "permutation_draws": 300}
    # A planted drop also suppresses new highs, so the synthetic world has few
    # signal days; the episode minimum is lowered, the day minimum is not.
    spec["thresholds"] = {**spec["thresholds"], "min_episodes": 5, "min_group_dates": 20}
    spec.update(overrides)
    return spec


def test_market_timing_finds_a_planted_drop(tmp_path):
    paths = market_world(tmp_path, planted_bps_per_day=-25)
    spec = parse_comparison(market_spec())
    result = evaluate_comparison(spec, BarRepository(paths.bars_root),
                                 prior_p_values=[], unknown_prior_trials=0)
    d = result.stats["per_horizon"]["20"]["discovery"]
    assert d["signal_days"] >= 20
    assert d["effect_bps"] > 200  # 20 sessions x 25 bps, diluted by stacking and overlap
    assert d["bootstrap"]["ci95_bps"][0] > 0
    assert result.gates[0].passed
    assert result.stats["oos"]["sign"] == "as predicted"


def test_market_timing_noise_fails_the_gate(tmp_path):
    paths = market_world(tmp_path, planted_bps_per_day=0)
    spec = parse_comparison(market_spec())
    result = evaluate_comparison(spec, BarRepository(paths.bars_root),
                                 prior_p_values=[], unknown_prior_trials=0)
    assert not result.gate_passed
    assert result.verdict == "reject"


# -- arm difference ------------------------------------------------------------------


def arms_world(tmp_path: Path, *, trend_bps: float, seed: int = 11) -> LabPaths:
    """Names alternate 120-session regimes: drifting with low noise, or mean-reverting.

    With trend_bps > 0, breakouts inside a drifting stretch keep going and
    breakouts inside a mean-reverting stretch fall back: the claimed effect.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-06-01", "2018-12-31")
    n = dates.size
    paths = _paths(tmp_path)
    repo = BarRepository(paths.bars_root)
    for name in ("SPY", "IWM", "IWN"):
        repo.write(name, _frame(dates, 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.009, n))),
                                5e7, rng))
    for j in range(40):
        logp = np.empty(n)
        logp[0] = np.log(50.0)
        anchor = logp[0]
        phase = rng.integers(0, 120)
        for t in range(1, n):
            trending = ((t + phase) // 120) % 2 == 0
            if trending:
                step = trend_bps / 1e4 + rng.normal(0, 0.008)
                anchor = logp[t - 1]
            else:
                step = -0.15 * (logp[t - 1] - anchor) + rng.normal(0, 0.015)
            logp[t] = logp[t - 1] + step
        repo.write(f"S{j:02d}", _frame(dates, np.exp(logp), 1e6, rng))
    return paths


def arms_spec(**overrides) -> dict:
    spec = yaml.safe_load((REPO / "hypotheses/SL-murphy-adx-trend-filter.yaml")
                          .read_text(encoding="utf-8"))
    spec["id"] = "SL-test-adx"
    spec["periods"] = {"discovery": {"start": dt.date(2016, 1, 4), "end": dt.date(2017, 9, 29)},
                       "out_of_sample": {"start": dt.date(2017, 10, 2),
                                         "end": dt.date(2018, 10, 31)}}
    spec["tests"] = {**spec["tests"], "bootstrap_resamples": 1000, "permutation_draws": 200}
    spec["thresholds"] = {**spec["thresholds"], "min_group_dates": 20}
    spec.update(overrides)
    return spec


def test_arm_difference_finds_planted_trend_persistence(tmp_path):
    paths = arms_world(tmp_path, trend_bps=40)
    spec = parse_comparison(arms_spec())
    result = evaluate_comparison(spec, BarRepository(paths.bars_root),
                                 prior_p_values=[], unknown_prior_trials=0)
    d = result.stats["discovery"]
    assert d["trades"]["a"] > 20 and d["trades"]["b"] > 20
    assert d["effect_bps"] > 100
    assert d["bootstrap"]["ci95_bps"][0] > 0
    assert result.gates[0].passed
    assert set(d["by_benchmark_effect_bps"]) == {"SPY", "IWM", "IWN"}
    # $50M a day at the start ($20-100M rung, 35 bps); trending names drift
    # past $100M (15 bps). Nothing may be charged outside those two rungs.
    assert 15.0 <= d["mean_cost_bps"]["a"] <= 35.0


def test_arm_difference_noise_fails_the_gate(tmp_path):
    paths = arms_world(tmp_path, trend_bps=0)
    spec = parse_comparison(arms_spec())
    result = evaluate_comparison(spec, BarRepository(paths.bars_root),
                                 prior_p_values=[], unknown_prior_trials=0)
    assert not result.gate_passed


# -- statistics -----------------------------------------------------------------------


def test_nw_difference_matches_the_classical_se_on_independent_data():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 4000)
    a = rng.random(4000) < 0.3
    out = nw_difference(np.arange(4000), a, y, horizon=1)
    classical = np.sqrt(y[a].var(ddof=1) / a.sum() + y[~a].var(ddof=1) / (~a).sum())
    assert out["diff"] == pytest.approx(y[a].mean() - y[~a].mean())
    assert out["se"] == pytest.approx(classical, rel=0.15)


def test_nw_difference_widens_for_overlapping_windows():
    rng = np.random.default_rng(1)
    daily = rng.normal(0, 0.01, 3020)
    y = np.convolve(daily, np.ones(20), "valid")[:3000]  # 20-day overlapping sums
    a = (np.arange(3000) // 100) % 2 == 0
    wide = nw_difference(np.arange(3000), a, y, horizon=20)
    classical = np.sqrt(y[a].var(ddof=1) / a.sum() + y[~a].var(ddof=1) / (~a).sum())
    assert wide["lags"] >= 20
    assert wide["se"] > 2 * classical


def test_month_bootstrap_signs_the_effect():
    rng = np.random.default_rng(2)
    month = np.repeat(np.arange(60), 20)
    a = rng.random(month.size) < 0.5
    y = rng.normal(0, 0.01, month.size) - 0.01 * a
    lower = month_bootstrap(month, a, y, -1.0, 2000, 7)
    assert lower["effect"] > 0 and lower["ci95"][0] > 0
    higher = month_bootstrap(month, a, y, 1.0, 2000, 7)
    assert higher["ci95"][1] < 0


def test_wilder_adx_separates_a_trend_from_a_range():
    n = 300
    idx = pd.RangeIndex(n)
    trend = pd.DataFrame({"x": 100 * np.exp(np.arange(n) * 0.01)}, index=idx)
    zig = pd.DataFrame({"x": 100 + np.where(np.arange(n) % 2 == 0, 1.0, -1.0)}, index=idx)
    for close, check in ((trend, lambda v: v > 40), (zig, lambda v: v < 20)):
        adx = wilder_adx(close * 1.005, close * 0.995, close, 14)
        assert check(float(adx.iloc[-1, 0]))


def test_adv_ladder_charges_by_rung():
    costs = ComparisonCosts("adv_ladder", rungs=((100e6, 15, 20), (20e6, 35, 50),
                                                 (5e6, 100, 150), (0, 400, 500)))
    base, stress = costs.per_trade(np.array([5e8, 5e7, 6e6, 1e3, np.nan]))
    assert list(np.round(base * 1e4)) == [15, 35, 100, 400, 400]
    assert list(np.round(stress * 1e4)) == [20, 50, 150, 500, 500]


# -- schema ----------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["SL-murphy-breadth-confirmation.yaml",
                                  "SL-murphy-adx-trend-filter.yaml"])
def test_the_shipped_specs_parse(path):
    spec = load_lab_spec(REPO / "hypotheses" / path)
    assert spec.drafted_by == "llm"
    assert spec.periods.discovery_end < spec.periods.oos_start


def test_schema_is_closed_and_ordered():
    with pytest.raises(SpecError, match="unknown key"):
        parse_comparison(market_spec(adopt=True))
    bad = market_spec()
    bad["periods"]["out_of_sample"]["start"] = dt.date(2015, 6, 1)
    with pytest.raises(SpecError, match="without overlap"):
        parse_comparison(bad)
    arms = arms_spec()
    arms["thresholds"] = {**arms["thresholds"], "min_episodes": 5}
    with pytest.raises(SpecError, match="unknown key"):
        parse_comparison(arms)
    ladder = arms_spec()
    ladder["costs"] = {"model": "adv_ladder", "rungs": [[0, 400, 500], [1e8, 15, 20]]}
    with pytest.raises(SpecError):
        parse_comparison(ladder)
    no_universe = arms_spec()
    del no_universe["universe"]
    with pytest.raises(SpecError, match="universe"):
        parse_comparison(no_universe)


def test_the_drafts_are_not_picked_up_by_the_nightly_glob():
    drafts = sorted((REPO / "hypotheses/drafts").glob("*.yaml"))
    assert drafts, "the blocked specs are kept as drafts"
    assert not set((REPO / "hypotheses").glob("*.yaml")) & set(drafts)


# -- lifecycle --------------------------------------------------------------------------


def test_comparison_is_locked_recorded_once_and_never_adopted(tmp_path):
    paths = market_world(tmp_path, planted_bps_per_day=0)
    raw = market_spec()
    paths.specs_dir.mkdir(parents=True)
    spec_file = paths.specs_dir / "SL-test-breadth.yaml"
    spec_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    spec = load_lab_spec(spec_file)
    registry = HypothesisRegistry(paths.registry)
    register(spec, registry, now=NOW)

    outcome = run_spec(spec, paths, now=NOW)
    entries = ResearchLedger(paths.ledger).read_all()
    assert len(entries) == 1 and entries[0]["adopt"] is False
    assert entries[0]["strategy_id"] == "SL-test-breadth"
    assert "WISDOM MARK" in outcome.report
    h = find_registration(HypothesisRegistry(paths.registry), "SL-test-breadth")
    assert h is not None and h.status.is_tested
    assert wisdom_mark(outcome.result) in ("tested_failed", "tested_mixed")

    with pytest.raises(LabError, match="already tested"):
        run_spec(spec, paths, now=NOW)

    changed = copy.deepcopy(raw)
    changed["thresholds"]["alpha"] = 0.10
    spec_file.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(LabError, match="changed after it was registered"):
        register(load_lab_spec(spec_file), HypothesisRegistry(paths.registry), now=NOW)


def test_nightly_runs_a_comparison_spec(tmp_path):
    paths = market_world(tmp_path, planted_bps_per_day=0)
    paths.specs_dir.mkdir(parents=True)
    (paths.specs_dir / "SL-test-breadth.yaml").write_text(
        yaml.safe_dump(market_spec()), encoding="utf-8")
    summary = nightly(paths, now=NOW)
    assert "  TESTED    SL-test-breadth" in summary


# -- the cache importer -------------------------------------------------------------------


def _cache_rows() -> list[dict]:
    raw_close = [100.0, 101.0, 102.0, 103.0, 52.0, 53.0]
    div_adj = 1 - 0.5 / 101.0  # 0.50 dividend, ex on day 2
    adj = [100 / 2 * div_adj, 101 / 2 * div_adj, 102 / 2, 103 / 2, 52.0, 53.0]
    volume = [2000, 2000, 2000, 2000, 1000, 1000]  # split-adjusted, as EODHD serves it
    days = pd.bdate_range("2024-01-02", periods=6)
    return [{"date": str(d.date()), "open": c, "high": c, "low": c, "close": c,
             "adjusted_close": round(a, 4), "volume": v}
            for d, c, a, v in zip(days, raw_close, adj, volume, strict=True)]


def test_cache_import_recovers_split_dividend_and_raw_volume(tmp_path):
    frame = cache_rows_to_frame(_cache_rows())
    assert list(frame["split_factor"]) == [1, 1, 1, 1, 2, 1]
    assert frame["div_cash"].iloc[2] == pytest.approx(0.5, abs=0.01)
    assert frame["div_cash"].drop(2).eq(0).all()
    assert frame["volume"].tolist() == pytest.approx([1000] * 6)

    repo = BarRepository(tmp_path / "historical")
    repo.write("XYZ", frame)
    stored = repo.read("XYZ", adjustment="total_return")["adj_close"].pct_change().dropna()
    served = pd.Series([r["adjusted_close"] for r in _cache_rows()]).pct_change().dropna()
    assert stored.to_numpy() == pytest.approx(served.to_numpy(), abs=1e-5)


def test_cache_import_refuses_the_sentinel_and_impossible_ratios():
    rows = _cache_rows()
    rows[3]["adjusted_close"] = 999999.9999
    with pytest.raises(CacheImportError, match="sentinel"):
        cache_rows_to_frame(rows)
    rows = _cache_rows()
    rows[4]["adjusted_close"] = rows[4]["adjusted_close"] * 1.10  # a 0.9 ratio
    with pytest.raises(CacheImportError, match="fits no corporate action"):
        cache_rows_to_frame(rows)
