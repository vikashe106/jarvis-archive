"""Only audited signal assignments may enter paper coverage."""

import datetime as dt
import json

import pytest

from jarvis.apex.catalyst_paper import CatalystPolicy, intake
from jarvis.apex.timing_coverage import timing_coverage
from scripts.paper_snapshot import build_scorecard

START = dt.datetime(2026, 12, 14, 15, tzinfo=dt.UTC)
NOW = START + dt.timedelta(hours=7)


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    policy = CatalystPolicy()
    write(tmp_path / "experiment.json", {
        "strategy_version": "1", "base_equity": "1000.00", "start": START.isoformat(), "hypothesis": "H-e993e7f5df",
        "policy": {k: str(v) for k, v in vars(policy).items()},
    })
    events = [dict(id=s, symbol="TEST", direction="positive", materiality="high",
                   first_seen=START.isoformat(), time=START.isoformat()) for s in ("a", "b")]
    fresh, hidden = intake(events, {}, start=START, policy=policy, as_of=START)
    write(tmp_path / "signals.json", {
        "a": fresh[0], "b": dict(hidden[0], status={"alert": "SUPPRESSED", "control": "SUPPRESSED"}),
    })
    with (tmp_path / "signals.jsonl").open("w", encoding="utf-8") as stream:
        for event, data in (("intake", fresh[0]), ("suppressed", hidden[0])):
            print(json.dumps(dict(data, at=START.isoformat(), event=event)), file=stream)
    (tmp_path / "alert").mkdir()
    return tmp_path


def test_refusal_attempts_never_inflate_pair_counts_or_manufacture_cash(root):
    refusal = dict(ts=START.isoformat(), sleeve="alert", signal_id="a", symbol="TEST")
    (root / "alert/refusals.jsonl").write_text((json.dumps(refusal) + "\n") * 30, encoding="utf-8")
    report = timing_coverage(root, NOW)
    assert report["assigned"] == report["suppressed"] == 1
    assert report["sleeves"]["alert"] == {"missed": 1, "refused": 1}
    assert report["sleeves"]["control"] == {"waiting": 1, "refused": None}
    assert report["reference_issues"] == 1 and "verdict" not in report


def test_submissions_and_closed_flags_cannot_produce_a_score(root):
    write(root / "alert/trades.jsonl", {"event": "close", "limit": 200})
    assert build_scorecard(root / "alert", []) == (None, [])
    signals = json.loads((root / "signals.json").read_bytes())
    signals["a"]["status"]["alert"] = "CLOSED"
    write(root / "signals.json", signals)
    with (root / "signals.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(dict(event="status", at=NOW.isoformat(), symbol="TEST",
                              signal_id="a", sleeve="alert", state="CLOSED")), file=stream)
    report = timing_coverage(root, NOW)
    assert report["sleeves"]["alert"]["unverified"] == 1 and "verdict" not in report


def test_drift_duplicate_or_partial_log_blocks_reporting(root):
    log = root / "signals.jsonl"
    original = log.read_text(encoding="utf-8")
    for broken in [original + original, original + "{", original.replace('"intake"', '"suppressed"')]:
        log.write_text(broken, encoding="utf-8")
        assert "error" in timing_coverage(root, NOW)
    log.write_text(original, encoding="utf-8")
    signals = json.loads((root / "signals.json").read_bytes())
    signals["a"]["control_slot"] = NOW.isoformat()
    write(root / "signals.json", signals)
    assert "error" in timing_coverage(root, NOW)


def test_cumulative_fills_never_mark_an_accepted_limit_as_profit(root):
    from jarvis.apex.timing_coverage import fill_totals
    from jarvis.execution.order_ledger import OrderLedger

    ledger = OrderLedger(root / "alert", clock=lambda: NOW)
    signals = {"a": {"event": "intake", "symbol": "TEST"}}
    observed = {}

    class Fake:
        def order_detail(self, cid):
            return observed[cid]

    def reserve(cid, side):
        ledger.reserve(cid, "TEST", side, 5, 110, measurement={"sleeve": "alert", "signal_id": "a"})
        ledger.mark(cid, "SUBMITTED")
        observed[cid] = dict(order_id="id" + cid, client_order_id=cid, side=side,
                             symbol="TEST", total_quantity="5", status="NEW", filled_quantity="0")

    def capture(cid, qty, avg, status):
        observed[cid].update(status=status, filled_quantity=str(qty), filled_avg_price=str(avg))
        ledger.reconcile(Fake())
        return fill_totals(ledger.path, "alert", signals)

    reserve("cancelled", "BUY")
    assert capture("cancelled", 0, 0, "CANCELED") == {}
    reserve("entry", "BUY")
    assert capture("entry", 2, 100, "PARTIALLY_FILLED")["a"]["cash"] == -200
    assert capture("entry", 5, 101, "FILLED")["a"]["cash"] == -505
    reserve("exit", "SELL")
    assert capture("exit", 0, 0, "NEW")["a"]["SELL"] == 0
    assert capture("exit", 2, 105, "PARTIALLY_FILLED")["a"]["cash"] == -295
    assert capture("exit", 3, 104, "PARTIALLY_FILLED")["a"]["SELL"] == 3
    assert timing_coverage(root, NOW)["sleeves"]["alert"]["open_shares"] == 2
    assert capture("exit", 5, 103, "FILLED")["a"]["cash"] == 10
    rows = ledger.path.read_text(encoding="utf-8").splitlines()
    with ledger.path.open("a", encoding="utf-8") as stream:
        print(rows[-1], file=stream)
    assert fill_totals(ledger.path, "alert", signals)["a"]["cash"] == 10
    events = list(map(json.loads, rows))
    next(r for r in events if r["cid"] == "exit")["measurement"]["signal_id"] = "b"
    signals["b"] = signals["a"]
    ledger.path.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    with pytest.raises(ValueError, match="Unmatched exit"):
        fill_totals(ledger.path, "alert", signals)


def test_comparison_requires_both_sleeves_and_retains_zero():
    from types import SimpleNamespace

    from scripts.paper_live import LiveBook

    def point(minute, value):
        return {"ts": (START + dt.timedelta(minutes=minute)).isoformat(), "value": value, "spy": 10}

    history = {"alert": [point(0, 5), point(5, 10), point(10, 0), point(15, 30)],
               "control": [point(6, 20), point(11, 25)]}
    book = SimpleNamespace(sleeves={"alert": (None, "alert")},
                           snapshot=SimpleNamespace(load_history=history.get),
                           RECORD_SECONDS=300)
    assert LiveBook.compare(book)["returns"] == {}
    book.sleeves["control"] = (None, "control")
    result = LiveBook.compare(book)
    assert result["returns"] == {"alert": -1., "control": .25, "spy": 0.}
    assert result["series"]["alert"][-1]["v"] == 0
    assert result["through"] == history["alert"][2]["ts"]


def test_resume_rejects_damaged_state_and_policy_drift_without_reset(root, tmp_path):
    from scripts.run_paper_catalyst import _resume_study

    assert _resume_study(tmp_path / "new", NOW) == ({}, {})
    path = root / "experiment.json"
    config = json.loads(path.read_bytes())
    for order in ("'high', 'medium'", "'medium', 'high'"):
        config["policy"]["materialities"] = "frozenset({" + order + "})"
        write(path, config)
        assert _resume_study(root, NOW)[1]["a"]["symbol"] == "TEST"
    config["policy"]["risk_per_trade"] = "0.99"
    write(path, config)
    with pytest.raises(ValueError, match="policy"):
        _resume_study(root, NOW)
    config["policy"]["risk_per_trade"] = str(CatalystPolicy().risk_per_trade)
    write(path, config)
    for name in ["signals.json", "experiment.json"]:
        file = root / name
        before = file.read_bytes()
        file.write_bytes(b"{")
        with pytest.raises(ValueError):
            _resume_study(root, NOW)
        assert file.read_bytes() == b"{"
        file.unlink()
        with pytest.raises((OSError, ValueError)):
            _resume_study(root, NOW)
        file.write_bytes(before)


def test_intake_never_uses_an_incomplete_feed(tmp_path):
    from scripts.run_paper_catalyst import _events

    path = tmp_path / "events.jsonl"
    with pytest.raises(FileNotFoundError):
        _events(path)
    for data in ["", "null", "{}", '{"id":"a"}\n{']:
        path.write_text(data, encoding="utf-8")
        with pytest.raises(ValueError):
            _events(path)
    write(path, {"id": "a"})
    assert _events(path) == [{"id": "a"}]


def test_reference_append_is_unavailable_until_matching_checkpoint(root):
    """A crash after the journal append and before the checkpoint write: the
    strict reader and the dashboard refuse the mismatch; the runner recovers
    by replaying the journal, and only its repair makes the two agree."""
    from jarvis.apex.timing_coverage import read_study
    from scripts.run_paper_catalyst import _resume_study

    levels = {"fixed_at": START.isoformat(), "reference_price": "100", "stop": "95", "target": "110"}
    row = dict(event="levels", at=START.isoformat(), signal_id="a", symbol="TEST", **levels)
    with (root / "signals.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(row), file=stream)
    with pytest.raises(ValueError, match="Levels differ"):
        read_study(root, NOW)
    assert "error" in timing_coverage(root, NOW)
    assert _resume_study(root, NOW)[1]["a"]["levels"] == levels  # recovered, not written
    assert "error" in timing_coverage(root, NOW)
    assert _resume_study(root, NOW, repair=True)[1]["a"]["levels"] == levels
    assert json.loads((root / "signals.json").read_bytes())["a"]["levels"] == levels
    assert _resume_study(root, NOW)[1]["a"]["levels"] == levels
    report = timing_coverage(root, NOW)
    assert report["undocumented"] == 1 and report["reference_issues"] == 0
