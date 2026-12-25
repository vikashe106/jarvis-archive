import datetime as dt
import json
import sqlite3

import pytest

from jarvis.apex import timing_coverage
from jarvis.research.opportunities import attribution, replay


@pytest.mark.parametrize("title,issuer,label", [
    ("Evercore ISI Upgrades Clorox to Outperform", "Evercore Inc.", "analyst_actor"),
    ("Evercore ISI Upgrades Clorox to Outperform", "CLOROX CO /DE/", "target_candidate"),
    ("Piper Sandler Upgrades Tenaris S.A. to Overweight", "PIPER SANDLER COMPANIES", "analyst_actor"),
    ("Piper Sandler Upgrades Tenaris S.A. to Overweight", "TENARIS SA", "target_candidate"),
    ("Gilat gets contract for SATCOM upgrades", "Gilat", "equipment_or_technology"),
    ("Cloudflare stocks surge after Jefferies upgrade lifts target", "Cloudflare Inc", "ambiguous"),
    ("Piper Sandler Upgrades Tenaris", "", "ambiguous"),
])
def test_roles(title, issuer, label):
    assert attribution(title, "news:analyst", issuer) == label


def test_replay_deduplication_and_rollback(tmp_path, monkeypatch):
    now = dt.datetime(2026, 12, 15, 18, tzinfo=dt.UTC)
    at = now.isoformat()
    source = dict(id="a", title="Example", kind="news:analyst", time=at, first_seen=at,
                  symbol="TEST", materiality="high", direction="positive")
    config = dict(start=at, hypothesis="fixture")
    intake = {"a": dict(source, event="intake", at=at)}
    monkeypatch.setattr(timing_coverage, "read_study", lambda *_: (config, {"a": {}}, intake, {}))
    for path in ["live", "reference", "paper/catalyst/alert"]:
        (tmp_path / path).mkdir(parents=True)
    (tmp_path / "reference/sec_tickers.json").write_text("{}")
    events = tmp_path / "live/catalysts.jsonl"
    events.write_text(json.dumps(source))
    log = tmp_path / "paper/catalyst/alert/refusals.jsonl"
    log.write_text(json.dumps(dict(sleeve="alert", signal_id="a", symbol="TEST", ts=at, blockers=["test"])))
    db = sqlite3.connect(":memory:")
    for _ in range(2):
        result = replay(tmp_path, db, now)
        assert result["refused_signals"] == {"alert": 1, "control": None}
        assert db.execute("SELECT COUNT(*) FROM observations").fetchone() == (4,)
    events.write_text(json.dumps(dict(source, id="b")) + "\n" + json.dumps(dict(source, direction="negative")))
    with pytest.raises(ValueError, match="history changed"):
        replay(tmp_path, db, now)
    assert db.execute("SELECT COUNT(*) FROM observations").fetchone() == (4,)
    db.close()
