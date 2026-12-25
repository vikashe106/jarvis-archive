"""The signal lab against synthetic data whose answer is known.

A planted edge must pass the five-test gate and pure noise must not; the lock,
the duplicate check and the weekly cap must refuse; the floors must read raw
prices; and nothing may see past its signal date.
"""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from jarvis.research.hypothesis_registry import HypothesisRegistry, HypothesisStatus
from jarvis.research.signal_lab.compare import load_lab_spec
from jarvis.research.signal_lab.data import _frames, load_panel
from jarvis.research.signal_lab.evaluate import (
    SPLIT_BUG_CANARY,
    Trades,
    _multiple_testing,
    evaluate,
)
from jarvis.research.signal_lab.runner import (
    MAX_NEW_HYPOTHESES_PER_WEEK,
    LabError,
    LabPaths,
    effective_cap,
    find_registration,
    nightly,
    register,
    run_spec,
)
from jarvis.research.signal_lab.signals import price_rule_candidates
from jarvis.research.signal_lab.spec import (
    PriceRuleSignal,
    SpecError,
    load_spec,
    parse_spec,
)
from jarvis.storage.bars import SCHEMA_COLUMNS, BarRepository

REPO = Path(__file__).resolve().parents[2]
NOW = dt.datetime(2026, 12, 9, 23, 0, tzinfo=dt.UTC)
N_SYMBOLS = 30
HORIZON = 10


# -- synthetic world ------------------------------------------------------------


def _calendar() -> pd.DatetimeIndex:
    return pd.bdate_range("2021-01-04", "2023-03-31")


def _frame(dates: pd.DatetimeIndex, closes: np.ndarray, opens: np.ndarray,
           volume: float, split_factor: np.ndarray | None = None) -> pd.DataFrame:
    return pd.DataFrame({
        "date": [d.date() for d in dates],
        "open": opens,
        "high": np.maximum(opens, closes) * 1.01,
        "low": np.minimum(opens, closes) * 0.99,
        "close": closes,
        "volume": np.full(dates.size, volume),
        "div_cash": np.zeros(dates.size),
        "split_factor": np.ones(dates.size) if split_factor is None else split_factor,
    })[SCHEMA_COLUMNS]


def _events(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """~240 public dates in 2022, one symbol each, spaced so holds rarely overlap."""
    period = np.flatnonzero((dates >= "2022-01-03") & (dates <= "2022-12-15"))
    rows = []
    for k, idx in enumerate(period[::1]):
        symbol = f"S{(k * 7) % N_SYMBOLS:02d}"
        rows.append({"ticker": symbol, "filed": dates[idx], "code": "P",
                     "shares": 2_000, "price": np.nan, "plan": "0"})
    frame = pd.DataFrame(rows)
    keep = rng.random(len(frame)) < 0.95
    return frame[keep].reset_index(drop=True)


def build_world(tmp_path: Path, *, planted_bps_per_day: float,
                seed: int = 3) -> LabPaths:
    rng = np.random.default_rng(seed)
    dates = _calendar()
    data_root = tmp_path / "data"
    repo = BarRepository(data_root / "historical")

    spy = 300 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, dates.size)))
    repo.write("SPY", _frame(dates, spy, np.r_[spy[0], spy[:-1]], 5e7))

    events = _events(dates, rng)
    drift = np.zeros((dates.size, N_SYMBOLS))
    for e in events.itertuples():
        s = dates.get_loc(e.filed)
        j = int(e.ticker[1:])
        # The planted edge accrues from the entry open to the planned exit.
        drift[s + 1: s + 1 + HORIZON, j] += planted_bps_per_day / 1e4

    for j in range(N_SYMBOLS):
        noise = rng.normal(0.0003, 0.015, dates.size)
        closes = 50 * np.exp(np.cumsum(noise + drift[:, j]))
        gap = rng.normal(0, 0.002, dates.size)
        opens = np.r_[closes[0], closes[:-1]] * np.exp(gap)
        # The planted move happens inside the session, after the open.
        repo.write(f"S{j:02d}", _frame(dates, closes, opens, 1e6))

    # Event prices consistent with the tape, so the wrong-listing guard passes.
    events["price"] = [
        float(repo.read(r.ticker, adjustment="none")
              .set_index("date").loc[r.filed.date(), "close"])
        for r in events.itertuples()
    ]
    events["shares"] = np.ceil(150_000 / events["price"])
    (data_root / "events").mkdir(parents=True, exist_ok=True)
    events.to_parquet(data_root / "events/buys.parquet")

    specs = tmp_path / "hypotheses"
    specs.mkdir()
    return LabPaths(
        specs_dir=specs,
        registry=tmp_path / "hypothesis_registry.jsonl",
        ledger=tmp_path / "research_ledger.jsonl",
        bars_root=data_root / "historical",
        data_root=data_root,
        reports_dir=data_root / "research/signal_lab",
    )


def spec_dict(**overrides) -> dict:
    base = {
        "id": "SL-test-buys-10d",
        "title": "Synthetic buys",
        "drafted_by": "llm",
        "registered": "2026-12-09",
        "rationale": "test",
        "prediction": "positive net excess",
        "period": {"start": "2022-01-01", "end": "2022-12-31"},
        "universe": {"source": "bar_store", "min_price": 5.0,
                     "min_median_dollar_volume": 10_000_000, "liquidity_lookback": 20},
        "signal": {
            "kind": "event_file", "path": "events/buys.parquet",
            "symbol_column": "ticker", "known_date_column": "filed",
            "row_filters": [{"column": "code", "op": "==", "value": "P"},
                            {"column": "plan", "op": "not_in", "value": ["1", "true"]}],
            "value_columns": ["shares", "price"], "min_event_value": 100_000,
            "price_column": "price", "max_price_deviation": 0.25,
        },
        "trade": {"side": "long", "entry": "next_open", "horizon_sessions": HORIZON,
                  "one_event_per_symbol_within": HORIZON},
        "benchmark": "SPY",
        "costs": {"round_trip_bps": 21.6, "stress_round_trip_bps": 40.0},
        "tests": {"bootstrap_resamples": 1000, "permutation_draws": 300,
                  "walk_forward_folds": 4, "seed": 11},
        "thresholds": {"alpha": 0.05, "min_net_edge_bps": 15.0,
                       "placebo_percentile": 0.95, "min_events": 100,
                       "min_signal_dates": 50, "min_positive_fold_share": 0.6},
    }
    for key, value in overrides.items():
        base[key] = value
    return base


def write_spec(paths: LabPaths, data: dict, name: str | None = None) -> Path:
    path = paths.specs_dir / f"{name or data['id']}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def edge_world(tmp_path_factory) -> LabPaths:
    return build_world(tmp_path_factory.mktemp("edge"), planted_bps_per_day=80.0)


@pytest.fixture(scope="module")
def noise_world(tmp_path_factory) -> LabPaths:
    return build_world(tmp_path_factory.mktemp("noise"), planted_bps_per_day=0.0)


# -- the spec -------------------------------------------------------------------


def test_every_committed_spec_is_valid() -> None:
    specs = sorted((REPO / "hypotheses").glob("*.yaml"))
    assert specs, "the worked example spec is missing"
    for path in specs:
        load_lab_spec(path)


def test_the_schema_is_closed() -> None:
    data = spec_dict()
    data["adopt"] = True
    with pytest.raises(SpecError, match="unknown key"):
        parse_spec(data)
    data = spec_dict()
    data["trade"] = {**data["trade"], "capital_usd": 500}
    with pytest.raises(SpecError, match="unknown key"):
        parse_spec(data)


@pytest.mark.parametrize("section,key,value,match", [
    ("trade", "side", "short", "cannot short"),
    ("costs", "round_trip_bps", 5.0, "21.6"),
    ("trade", "horizon_sessions", 250, "outside"),
    ("thresholds", "alpha", 0.5, "above the maximum"),
])
def test_unrunnable_choices_are_refused(section, key, value, match) -> None:
    data = spec_dict()
    data[section] = {**data[section], key: value}
    with pytest.raises(SpecError, match=match):
        parse_spec(data)


def test_signal_path_cannot_leave_the_data_root() -> None:
    data = spec_dict()
    data["signal"] = {**data["signal"], "path": "../secrets.parquet"}
    with pytest.raises(SpecError, match="inside"):
        parse_spec(data)


def test_hashes_lock_values_and_ignore_formatting() -> None:
    base = parse_spec(spec_dict())
    reformatted = parse_spec(yaml.safe_load(yaml.safe_dump(spec_dict(), indent=4)))
    assert reformatted.spec_hash == base.spec_hash

    as_float = spec_dict()
    as_float["signal"] = {**as_float["signal"], "min_event_value": 100_000.0}
    assert parse_spec(as_float).spec_hash == base.spec_hash

    changed = spec_dict()
    changed["trade"] = {**changed["trade"], "horizon_sessions": 5}
    assert parse_spec(changed).spec_hash != base.spec_hash
    assert parse_spec(changed).behaviour_hash != base.behaviour_hash

    renamed = parse_spec(spec_dict(id="SL-test-renamed", title="Other words"))
    assert renamed.spec_hash != base.spec_hash
    assert renamed.behaviour_hash == base.behaviour_hash


# -- registration -----------------------------------------------------------------


def test_a_spec_edited_after_registration_is_refused(tmp_path) -> None:
    registry = HypothesisRegistry(tmp_path / "reg.jsonl")
    register(parse_spec(spec_dict()), registry, now=NOW)
    edited = spec_dict()
    edited["thresholds"] = {**edited["thresholds"], "min_net_edge_bps": 5.0}
    with pytest.raises(LabError, match="changed after it was registered"):
        register(parse_spec(edited), registry, now=NOW)


def test_registering_twice_unchanged_is_idempotent(tmp_path) -> None:
    registry = HypothesisRegistry(tmp_path / "reg.jsonl")
    first = register(parse_spec(spec_dict()), registry, now=NOW)
    again = register(parse_spec(spec_dict()), registry, now=NOW)
    assert first.hypothesis_id == again.hypothesis_id
    assert len(registry.all()) == 1


def test_a_renamed_copy_is_a_rerun_not_a_new_hypothesis(tmp_path) -> None:
    registry = HypothesisRegistry(tmp_path / "reg.jsonl")
    register(parse_spec(spec_dict()), registry, now=NOW)
    with pytest.raises(LabError, match="same experiment"):
        register(parse_spec(spec_dict(id="SL-test-copy")), registry, now=NOW)


def _variant(n: int) -> dict:
    data = spec_dict(id=f"SL-test-variant-{n}")
    data["trade"] = {**data["trade"], "horizon_sessions": 2 + n % 50}
    return data


def test_the_weekly_cap_refuses_extra_hypotheses(tmp_path) -> None:
    registry = HypothesisRegistry(tmp_path / "reg.jsonl")
    for n in range(MAX_NEW_HYPOTHESES_PER_WEEK):
        register(parse_spec(_variant(n)), registry, now=NOW)
    with pytest.raises(LabError, match="weekly cap"):
        register(parse_spec(_variant(99)), registry, now=NOW)
    # A week later the window has rolled.
    register(parse_spec(_variant(99)), registry, now=NOW + dt.timedelta(days=8))


def test_the_cap_can_be_lowered_and_never_raised() -> None:
    assert effective_cap(None) == MAX_NEW_HYPOTHESES_PER_WEEK
    assert effective_cap(1000) == MAX_NEW_HYPOTHESES_PER_WEEK
    assert effective_cap(0) == 0
    assert effective_cap(-3) == 0


def test_an_unregistered_spec_cannot_run(edge_world) -> None:
    with pytest.raises(LabError, match="not registered"):
        run_spec(parse_spec(spec_dict(id="SL-never-registered")), edge_world,
                 record=False, now=NOW)


# -- the data -------------------------------------------------------------------


def test_one_read_matches_read_with_adjust_ohlc(tmp_path) -> None:
    """`_frames` adjusts once; it must equal what read(adjust_ohlc=True) gives."""
    dates = pd.bdate_range("2022-01-03", periods=60)
    closes = np.r_[np.full(30, 400.0), np.full(30, 100.0)]
    split = np.ones(60)
    split[30] = 4.0  # 4-for-1 on day 30
    repo = BarRepository(tmp_path)
    repo.write("XYZ", _frame(dates, closes, closes * 0.99, 1e6, split))

    _raw, adjusted = _frames(repo, "XYZ", dates[0].date(), dates[-1].date())
    reference = repo.read("XYZ", adjustment="total_return", adjust_ohlc=True)
    for column in ("open", "close"):
        np.testing.assert_allclose(adjusted[column].to_numpy(),
                                   reference[column].to_numpy())
    # And no 300% day appears at the split.
    returns = adjusted["close"].pct_change().dropna().abs()
    assert returns.max() < 0.01


def test_liquidity_floors_read_raw_prices_not_adjusted(tmp_path) -> None:
    """A $2 stock that later reverse-splits 1-for-10 is NOT a $20 stock."""
    dates = pd.bdate_range("2022-01-03", periods=80)
    raw = np.r_[np.full(50, 2.0), np.full(30, 20.0)]
    split = np.ones(80)
    split[50] = 0.1  # 1-for-10 reverse split
    repo = BarRepository(tmp_path)
    repo.write("SPY", _frame(dates, np.full(80, 400.0), np.full(80, 400.0), 1e8))
    repo.write("PENNY", _frame(dates, raw, raw, 50_000_000, split))
    panel = load_panel(repo, symbols=["PENNY"], benchmark="SPY",
                       start=dates[0].date(), end=dates[-1].date())
    # Adjusted history shows ~$20 throughout ...
    assert np.nanmin(panel.adj_close[:, 0]) > 19
    eligible = panel.eligibility(5.0, 1_000_000, 20)
    # ... but before the split it traded at $2 and must fail a $5 floor.
    assert not eligible[:50, 0].any()
    assert eligible[70:, 0].all()


def test_price_features_cannot_see_the_future(edge_world) -> None:
    """The project's standing look-ahead test: truncate, recompute, compare."""
    repo = BarRepository(edge_world.bars_root)
    symbols = [f"S{j:02d}" for j in range(N_SYMBOLS)]
    full = load_panel(repo, symbols=symbols, benchmark="SPY",
                      start=dt.date(2021, 1, 4), end=dt.date(2023, 3, 31))
    cut = load_panel(repo, symbols=symbols, benchmark="SPY",
                     start=dt.date(2021, 1, 4), end=dt.date(2022, 6, 30))
    for feature in PriceRuleSignal.FEATURES:
        rule = PriceRuleSignal(feature=feature, lookback=20, op=">", threshold=0.0)
        a = price_rule_candidates(rule, full)
        b = price_rule_candidates(rule, cut)
        horizon = cut.dates.size
        keep = a.signal_idx < horizon
        np.testing.assert_array_equal(a.signal_idx[keep], b.signal_idx)
        np.testing.assert_array_equal(a.columns[keep], b.columns)


# -- end to end -----------------------------------------------------------------


def test_a_planted_edge_passes_and_is_recorded_once(edge_world) -> None:
    paths = edge_world
    spec_path = write_spec(paths, spec_dict())
    spec = load_spec(spec_path)
    paths.ledger.write_text('{"prior": "entry, must survive untouched"}\n',
                            encoding="utf-8")
    before = paths.ledger.read_bytes()

    registry = HypothesisRegistry(paths.registry)
    register(spec, registry, now=NOW)
    outcome = run_spec(spec, paths, now=NOW)
    result = outcome.result

    assert result.gate_passed, outcome.report
    assert result.verdict == "inconclusive"  # a pass is never "adopt"
    assert all(g.passed for g in result.gates)
    assert result.stats["mean_net_bps"] > 200

    after = paths.ledger.read_bytes()
    assert after.startswith(before), "the ledger was rewritten, not appended"
    new_lines = after[len(before):].decode("utf-8").splitlines()
    assert len(new_lines) == 1
    entry = yaml.safe_load(new_lines[0])
    assert entry["entry_type"] == "signal_lab"
    assert entry["adopt"] is False
    assert entry["strategy_version"] == spec.spec_hash[:12]

    status = find_registration(HypothesisRegistry(paths.registry), spec.id).status
    assert status is HypothesisStatus.TESTED_SUPPORTED
    assert outcome.report_path.exists()
    assert "#" not in outcome.report and "**" not in outcome.report  # not markdown

    with pytest.raises(LabError, match="already tested"):
        run_spec(spec, paths, now=NOW)

    # Reproducible: an unrecorded rerun gives identical numbers and writes nothing.
    again = run_spec(spec, paths, record=False, now=NOW)
    assert again.result.stats == result.stats
    assert paths.ledger.read_bytes() == after


def test_noise_is_rejected(noise_world) -> None:
    spec = parse_spec(spec_dict())
    register(spec, HypothesisRegistry(noise_world.registry), now=NOW)
    outcome = run_spec(spec, noise_world, now=NOW)
    assert not outcome.result.gate_passed
    assert outcome.result.verdict == "reject"
    status = find_registration(HypothesisRegistry(noise_world.registry), spec.id).status
    assert status is HypothesisStatus.TESTED_REJECTED


def test_an_edge_too_small_to_pay_for_is_rejected_on_costs(tmp_path) -> None:
    paths = build_world(tmp_path, planted_bps_per_day=1.5)
    spec = parse_spec(spec_dict())
    register(spec, HypothesisRegistry(paths.registry), now=NOW)
    gates = {g.test: g for g in run_spec(spec, paths, now=NOW).result.gates}
    assert not gates["4_survives_costs"].passed


def test_a_thin_sample_is_inconclusive_and_unassessed_counts_as_failure(tmp_path) -> None:
    paths = build_world(tmp_path, planted_bps_per_day=80.0)
    data = spec_dict(period={"start": "2022-01-01", "end": "2022-02-15"})
    spec = parse_spec(data)
    register(spec, HypothesisRegistry(paths.registry), now=NOW)
    result = run_spec(spec, paths, now=NOW).result
    assert result.verdict == "inconclusive"
    assert not result.gate_passed
    assert all("not assessed" in g.detail for g in result.gates)


def test_the_split_bug_canary_marks_the_run_untrustworthy(edge_world) -> None:
    spec = parse_spec(spec_dict())
    panel = load_panel(BarRepository(edge_world.bars_root), symbols=["S00"],
                       benchmark="SPY", start=dt.date(2022, 1, 1),
                       end=dt.date(2022, 12, 31))
    frame = pd.DataFrame([{
        "symbol": "S00", "column": 0, "signal_idx": 5, "entry_idx": 6,
        "entry_date": panel.dates[6], "gross": SPLIT_BUG_CANARY * 2,
        "benchmark": 0.0, "excess": 10.0, "net": 10.0, "net_stress": 10.0,
    }])
    result = evaluate(spec, panel, Trades(frame, __import__("collections").Counter(), 0),
                      np.ones((panel.dates.size, 1), dtype=bool),
                      prior_p_values=[], unknown_prior_trials=0)
    assert result.verdict == "untrustworthy"
    assert not result.gate_passed


def test_holm_with_unknown_prior_p_values_is_conservative() -> None:
    out = _multiple_testing(0.01, prior_p_values=[], unknown_prior_trials=9)
    assert out["trials"] == 10
    assert out["adjusted_p"] == pytest.approx(0.10)
    # Known smaller priors can only lower it, never raise it above m * p.
    known = _multiple_testing(0.01, prior_p_values=[0.001, 0.002],
                              unknown_prior_trials=7)
    assert known["adjusted_p"] <= 0.10 + 1e-12


def test_a_delisted_name_exits_at_its_last_print(tmp_path) -> None:
    paths = build_world(tmp_path, planted_bps_per_day=0.0)
    repo = BarRepository(paths.bars_root)
    dates = _calendar()
    events = pd.read_parquet(paths.data_root / "events/buys.parquet")
    first = events[(events["ticker"] == "S00") & (events["filed"] >= "2022-03-01")]
    # Stop printing four sessions into the hold that this event opens.
    stop = dates.get_loc(first["filed"].iloc[0]) + 5
    frame = repo.read("S00", adjustment="none")
    # Rewrite S00 so it stops trading mid-hold (keep rows up to `stop`).
    repo.path_for("S00").unlink()
    repo.write("S00", frame[frame["date"] <= dates[stop].date()])
    spec = parse_spec(spec_dict())
    register(spec, HypothesisRegistry(paths.registry), now=NOW)
    outcome = run_spec(spec, paths, record=False, now=NOW)
    assert outcome.result.counts["exited_early_last_print"] >= 1


def test_nightly_blocks_without_data_and_records_nothing(tmp_path) -> None:
    paths = build_world(tmp_path, planted_bps_per_day=0.0)
    data = copy.deepcopy(spec_dict())
    data["signal"]["path"] = "events/missing.parquet"
    write_spec(paths, data)
    summary = nightly(paths, now=NOW)
    assert "BLOCKED" in summary
    assert not paths.ledger.exists() or paths.ledger.read_text(encoding="utf-8") == ""
    reg = find_registration(HypothesisRegistry(paths.registry), data["id"])
    assert reg is not None and reg.status is HypothesisStatus.PRE_REGISTERED


def test_nightly_runs_once_and_then_reports_done(tmp_path) -> None:
    paths = build_world(tmp_path, planted_bps_per_day=0.0)
    write_spec(paths, spec_dict())
    first = nightly(paths, now=NOW)
    assert "TESTED" in first
    second = nightly(paths, now=NOW + dt.timedelta(days=1))
    assert "  done " in second and "  TESTED " not in second
    assert len(paths.ledger.read_text(encoding="utf-8").splitlines()) == 1


def test_nightly_refuses_a_spec_edited_after_its_run(tmp_path) -> None:
    paths = build_world(tmp_path, planted_bps_per_day=0.0)
    path = write_spec(paths, spec_dict())
    nightly(paths, now=NOW)
    edited = spec_dict()
    edited["thresholds"] = {**edited["thresholds"], "alpha": 0.10}
    path.write_text(yaml.safe_dump(edited), encoding="utf-8")
    summary = nightly(paths, now=NOW + dt.timedelta(days=1))
    assert "REFUSED" in summary and "changed after" in summary
