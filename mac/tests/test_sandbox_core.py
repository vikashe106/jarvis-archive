import sandbox_core as scc
from open_risk import OpenPosition


def test_core_weight_basic():
    assert scc.core_weight(2000.0, 1600.0) == 0.80
    assert scc.core_weight(0.0, 100.0) == 0.0


def test_core_drift_hold_within_band():
    d = scc.core_drift(2000.0, 1600.0)   # exactly on target
    assert d["action"] == "hold"


def test_core_drift_flags_beyond_band():
    d = scc.core_drift(2000.0, 1200.0)   # 60% actual vs 80% target -> 20pp under
    assert d["action"] == "REBALANCE"
    assert d["side"] == "add"


def test_core_drift_trim_when_over_target():
    d = scc.core_drift(2000.0, 1900.0)   # 95% actual vs 80% target
    assert d["action"] == "REBALANCE"
    assert d["side"] == "trim"


def test_satellite_bankroll():
    assert scc.satellite_bankroll(2000.0, 1600.0) == 400.0
    assert scc.satellite_bankroll(2000.0, 2100.0) == 0.0   # never negative


def test_exclude_core_from_dict_positions():
    positions = [{"ticker": "VOO", "value": 1600}, {"ticker": "MRVL", "value": 200}]
    out = scc.exclude_core(positions)
    assert [p["ticker"] for p in out] == ["MRVL"]


def test_exclude_core_from_openposition_objects():
    positions = [OpenPosition("VOO", 500.0, None, 3.2),
                 OpenPosition("LRCX", 339.0, 300.0, 0.5)]
    out = scc.exclude_core(positions)
    assert [p.ticker for p in out] == ["LRCX"]
    # confirms the fix: VOO's None-stop would otherwise trip open_risk's
    # "unknown stop -> reduced" gate even though it's core, not swing risk.


def test_format_core_status_hold():
    s = scc.format_core_status(2000.0, 1600.0)
    assert "CORE (VOO)" in s and "80%" in s
    assert "within band" in s
    assert "Satellite" in s and "$400.00" in s


def test_format_core_status_rebalance():
    s = scc.format_core_status(2000.0, 1000.0)
    assert "BUY MORE VOO" in s
