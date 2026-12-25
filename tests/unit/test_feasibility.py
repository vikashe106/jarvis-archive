"""A $1M paper book scaled to the real account: whole shares, no borrowing."""

from jarvis.apex.feasibility import scale


def test_expensive_names_round_to_zero_and_are_named() -> None:
    out = scale([{"symbol": "ASML", "value": 28000, "price": 1718},
                 {"symbol": "WB", "value": 48000, "price": 6.5}], paper_nav=1_000_000, nav=2000)
    by = {p["symbol"]: p for p in out["positions"]}
    assert by["ASML"]["shares"] == 0 and not by["ASML"]["feasible"]
    assert "of the account" in by["ASML"]["reason"]
    assert by["WB"]["shares"] == 14 and by["WB"]["feasible"]
    assert out["infeasible"] == ["ASML"] and out["feasible"] == 1


def test_never_spends_more_than_the_account() -> None:
    pos = [{"symbol": f"S{i}", "value": 140000, "price": 10} for i in range(8)]  # 112% invested
    out = scale(pos, paper_nav=1_000_000, nav=1000, max_position_pct=1.0)
    assert sum(p["shares"] * p["price"] for p in out["positions"]) <= 1000


def test_position_cap_applies_at_real_size() -> None:
    out = scale([{"symbol": "A", "value": 300000, "price": 10}], paper_nav=1_000_000, nav=1000)
    assert out["positions"][0]["real_weight"] <= 0.15


def test_latest_account_observation_never_resurrects_a_prior_value(tmp_path, monkeypatch):
    import datetime as dt
    import json

    from jarvis.apex import feasibility

    now = dt.datetime(2026, 12, 14, 21, 15, tzinfo=dt.UTC)
    monkeypatch.setattr(feasibility, "utc_now", lambda: now)
    path = tmp_path / "history.jsonl"

    def row(value, stamp=now):
        return json.dumps({"ts": stamp.isoformat(), "accounts": {feasibility.IN_SCOPE_ACCOUNT: value}})

    for last, expected in [(row(0), 0), (row(175.1), 175.1), (row(-1), None), ("{}", None),
                           ("{", None), (row(2000, now - dt.timedelta(days=7)), None),
                           (row(100, now + dt.timedelta(minutes=1)), None)]:
        path.write_text(row(175.1) + "\n" + last + "\n", encoding="utf-8")
        assert feasibility.real_nav(path) == expected


def test_missing_quotes_and_subminimum_sizes_stay_in_denominator():
    holdings = [{"symbol": "SMALL", "price": 10, "value": 10},
                {"symbol": "MISSING", "price": None, "value": 100}]
    for nav in (0, 1000):
        result = scale(holdings, 1000, nav)
        assert result["total"] == 2 and result["feasible"] == 0
        assert result["weight_kept"] is None
        assert set(result["infeasible"]) == {"SMALL", "MISSING"}
