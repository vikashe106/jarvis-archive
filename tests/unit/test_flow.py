"""Free order-flow and options-flow collection (jarvis/research/flow.py)."""

from __future__ import annotations

import datetime as dt
import json
import math
from types import SimpleNamespace

import httpx
import pandas as pd
from pydantic import SecretStr

from jarvis.research import flow

DAY = dt.date(2026, 12, 11)
FINRA_TEXT = (
    "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
    "20261211|AAA|400|10|1000|B,Q,N\n"
    "20261211|BBB|0|0|0|Q\n"
    "20261211|CCC|x|0|5|Q\n"
)


def snap(day: str, v: float, vw: float, delta=None, iv=None) -> dict:
    return {"dailyBar": {"t": f"{day}T05:00:00Z", "v": v, "vw": vw, "c": vw},
            "greeks": {"delta": delta} if delta is not None else {}, "impliedVolatility": iv}


def test_finra_parse_keeps_valid_rows_and_dates_availability() -> None:
    frame = flow.parse_finra(FINRA_TEXT, DAY)
    assert list(frame["symbol"]) == ["AAA"]                     # zero volume and junk dropped
    assert frame["short_ratio"].iloc[0] == 0.4
    assert frame["available_at"].iloc[0] == "2026-12-11T23:00:00+00:00"  # 18:00 ET, after the session


def test_options_aggregate_counts_only_contracts_that_traded_that_day() -> None:
    snaps = {
        "AAA261224C00100000": snap("2026-12-11", 100, 2.0, delta=0.52, iv=0.40),
        "AAA261224C00120000": snap("2026-12-11", 50, 0.5, delta=0.20, iv=0.55),
        "AAA261224P00090000": snap("2026-12-11", 300, 1.0),
        "AAA261224P00080000": snap("2026-12-10", 999, 1.0),     # stale bar: yesterday
        "AAA261212C00100000": snap("2026-12-11", 10, 1.0, delta=0.50, iv=0.90),  # 1 day out: not ATM ref
        "junk": snap("2026-12-11", 1, 1.0),
    }
    row = flow.aggregate_option_snapshots("AAA", snaps, DAY)
    assert row["call_volume"] == 160 and row["put_volume"] == 300
    assert row["put_call_volume"] == 300 / 160
    assert row["call_premium"] == (100 * 2.0 + 50 * 0.5 + 10 * 1.0) * 100
    assert row["atm_call_iv"] == 0.40                            # nearest 0.5 delta, 7-45 days out
    assert row["contracts_traded"] == 4


def test_options_aggregate_returns_none_when_nothing_traded() -> None:
    assert flow.aggregate_option_snapshots("AAA", {"AAA261224C00100000": snap("2026-12-10", 5, 1)}, DAY) is None


def _client(fail: set[str] = frozenset()) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host in fail:
            return httpx.Response(500)
        if host == "cdn.finra.org":
            return httpx.Response(200, text=FINRA_TEXT)
        if host == "cdn.cboe.com":
            return httpx.Response(200, json={"ratios": [{"name": "TOTAL PUT/CALL RATIO", "value": "0.91"},
                                                        {"name": "BROKEN", "value": "n/a"}]})
        if host == "data.alpaca.markets":
            if request.url.path.endswith("/NOOPT"):
                return httpx.Response(404)
            return httpx.Response(200, json={"snapshots": {
                "AAA261224C00100000": snap("2026-12-11", 100, 2.0, delta=0.5, iv=0.4)}})
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handle))


SETTINGS = SimpleNamespace(alpaca_api_key=SecretStr("KEY-7f3a"), alpaca_api_secret=SecretStr("SECRET-9b1c"))


def test_collect_daily_writes_every_source(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(flow, "ALPACA_PAUSE", 0)
    report = flow.collect_daily(tmp_path, DAY, settings=SETTINGS, names=["AAA", "NOOPT"],
                                http=_client(), log=lambda _m: None)
    assert report["ok"] == ["finra_short", "cboe", "options"] and report["failed"] == {}
    assert report["options_names"] == 1 and report["cboe_total_put_call"] == 0.91
    assert "7f3a" not in json.dumps(report) and "9b1c" not in json.dumps(report)
    assert len(pd.read_parquet(tmp_path / "finra_short/2026-12-11.parquet")) == 1
    cboe = [json.loads(x) for x in (tmp_path / "cboe_ratios.jsonl").read_text().splitlines()]
    assert cboe[0]["total_put_call_ratio"] == 0.91 and "broken" not in cboe[0]
    # A rerun of the same day replaces that day rather than duplicating it.
    flow.collect_daily(tmp_path, DAY, settings=SETTINGS, names=["AAA"], http=_client(), log=lambda _m: None)
    assert len((tmp_path / "cboe_ratios.jsonl").read_text().splitlines()) == 1


def test_a_failed_source_is_named_and_others_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(flow, "ALPACA_PAUSE", 0)
    report = flow.collect_daily(tmp_path, DAY, settings=SimpleNamespace(), names=["AAA"],
                                http=_client(fail={"cdn.finra.org"}), log=lambda _m: None)
    assert report["ok"] == ["cboe"]
    assert report["failed"] == {"finra_short": "HTTPStatusError", "options": "no Alpaca data key"}


def test_unposted_finra_file_is_not_an_error_value(tmp_path) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    assert flow.finra_short_volume(client, DAY) is None


def test_backfill_fetches_only_missing_sessions(tmp_path) -> None:
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        ymd = request.url.path.rsplit("CNMSshvol", 1)[1][:8]
        seen.append(ymd)
        return httpx.Response(200, text=FINRA_TEXT.replace("20261211", ymd))

    client = httpx.Client(transport=httpx.MockTransport(handle))
    assert flow.backfill_finra(tmp_path, DAY, 5, http=client) == 5
    assert seen == ["20261204", "20261207", "20261208", "20261209", "20261210"]  # trading days only
    assert flow.backfill_finra(tmp_path, DAY, 5, http=client) == 0


def test_z_scores_need_a_baseline(tmp_path) -> None:
    folder = tmp_path / "finra_short"
    folder.mkdir()
    days = pd.bdate_range("2026-11-02", "2026-12-11")
    for i, d in enumerate(days):
        ratio = 0.9 if d.date() == DAY else 0.4 + 0.01 * (i % 3)
        pd.DataFrame([{"date": d.date().isoformat(), "symbol": "AAA", "short_ratio": ratio}]).to_parquet(
            folder / f"{d.date().isoformat()}.parquet")
    # today: AAA spikes, and NEW appears with no history
    pd.DataFrame([{"date": DAY.isoformat(), "symbol": "AAA", "short_ratio": 0.9},
                  {"date": DAY.isoformat(), "symbol": "NEW", "short_ratio": 0.9}]).to_parquet(
        folder / f"{DAY.isoformat()}.parquet")
    feats = flow.flow_features(tmp_path, DAY).set_index("symbol")
    assert feats.loc["AAA", "short_ratio_z"] > 10       # far outside its own history
    assert math.isnan(feats.loc["NEW", "short_ratio_z"])  # no history: no z-score
