"""Offline opportunity replay. Current issuer names are diagnostic only.

Run python -m jarvis.research.opportunities DATA_ROOT. Never reads account
credentials, contacts providers, or writes into the paper study.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

VERSION = "review-2"
_ACTION = re.compile(
    r"\b(?:upgrades?|downgrades?|(?:raises?|cuts?|lowers?) (?:the )?price target (?:on|for))\s+",
    re.I,
)
_TECH = re.compile(r"\b(?:satcom|software|hardware|equipment|network|system|infrastructure) upgrades?\b", re.I)
_SUFFIX = re.compile(
    r"(?:\s+(?:inc|corp|corporation|co|company|companies|ltd|plc|sa|holdings|group|limited|de))+$"
)


def words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def attribution(title: str, kind: str, issuer: str) -> str:
    """Only explicit actor/action/target forms. No inference of expected return."""
    if _TECH.search(title):
        return "equipment_or_technology"
    action = _ACTION.search(title)
    if not action:
        return "ambiguous" if kind == "news:analyst" else "unreviewed"
    name = _SUFFIX.sub("", words(issuer))
    if len(name) < 4 or name in {"first", "bank", "global", "american", "international"}:
        return "ambiguous"
    actor = words(title[:action.start()])
    target = words(title[action.end():])
    if not actor or not target or _ACTION.search(title[action.end():]):
        return "ambiguous"
    match = rf"\b{re.escape(name)}\b"
    if re.search(match, actor):
        if re.fullmatch(match + r"(?: isi| securities| research)?", actor) and not re.search(match, target):
            return "analyst_actor"
        return "ambiguous"
    if re.match(match, target) and not re.search(r"\b(and|or|vs)\b", target):
        return "target_candidate"
    return "ambiguous"


def instant(value: str) -> dt.datetime:
    stamp = dt.datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Undated timezone")
    return stamp.astimezone(dt.UTC)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def replay(root: Path, db: sqlite3.Connection, now: dt.datetime) -> dict:
    from jarvis.apex.timing_coverage import read_study

    study = root / "paper/catalyst"
    config, signals, intake, _ = read_study(study, now)
    start = instant(config["start"])
    study_id = config["hypothesis"] + "/" + config["start"]
    raw = (root / "reference/sec_tickers.json").read_bytes()
    names = {}
    for item in json.loads(raw).values():
        ticker = item["ticker"]
        if names.setdefault(ticker, item["title"]) != item["title"]:
            names[ticker] = ""
    snapshot = digest(raw)
    events = {}
    for row in rows(root / "live/catalysts.jsonl"):
        seen = instant(row["first_seen"])
        if start <= seen <= now:
            if not row["id"] or row["id"] in events:
                raise ValueError("Duplicate or missing event identity")
            events[row["id"]] = row

    def save(key, category, event_id, payload):
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
        prior = db.execute("SELECT payload FROM observations WHERE study=? AND observation=?",
                           (study_id, key)).fetchone()
        if prior:
            if prior[0] != encoded:
                raise ValueError("Source history changed")
            return
        db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?)",
                   (study_id, key, category, event_id, now.isoformat(), encoded))

    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS observations(
            study TEXT, observation TEXT, category TEXT, event_id TEXT,
            recorded_at TEXT, payload TEXT, PRIMARY KEY(study, observation))""")
        db.execute("BEGIN IMMEDIATE")
        summary = Counter()
        for sid, row in events.items():
            symbol = row["symbol"]
            if sid in intake and any(row[k] != intake[sid][k] for k in ("symbol", "kind", "materiality")):
                raise ValueError("Assignment identity mismatch")
            if sid in intake and (row["title"][:200] != intake[sid]["title"]
                                  or instant(row["first_seen"]) != instant(intake[sid]["first_seen"])):
                raise ValueError("Assignment source changed")
            save("event/" + sid, "event", sid, {
                k: row[k] for k in ("symbol", "time", "first_seen", "kind", "title", "materiality", "direction")
            })
            issuer = names.get(symbol, "")
            label = attribution(row["title"], row["kind"], issuer)
            if instant(row["time"]) > instant(row["first_seen"]):
                label = "invalid_time"
            save(f"{VERSION}/{snapshot}/{sid}", "retrospective", sid,
                 dict(version=VERSION, issuer=issuer, directory=snapshot, label=label))
            if sid in intake and intake[sid]["event"] == "intake":
                summary[label] += 1
        if intake.keys() - events.keys():
            raise ValueError("Missing original catalysts")
        for sid, item in intake.items():
            save("assignment/" + sid, item["event"], sid,
                 {k: item.get(k) for k in ("at", "reason", "control_slot", "time_stop", "evidence_hash")})
            if levels := signals[sid].get("levels"):
                save("reference/" + sid, "reference", sid, levels)
        refused = {}
        for sleeve in ("alert", "control"):
            path = study / sleeve / "refusals.jsonl"
            if not path.exists():
                refused[sleeve] = None
                continue
            distinct = set()
            for row in rows(path):
                sid = row["signal_id"]
                if (row["sleeve"] != sleeve or intake[sid]["event"] != "intake"
                        or row["symbol"] != intake[sid]["symbol"]
                        or not instant(intake[sid]["at"]) <= instant(row["ts"]) <= now):
                    raise ValueError("Invalid refusal")
                distinct.add(sid)
                save(f"refusal/{sleeve}/{sid}/{row['ts']}", "refusal", sid,
                     dict(sleeve=sleeve, ts=row["ts"], blockers=row["blockers"]))
            refused[sleeve] = len(distinct)
    return dict(events=len(events), assigned=dict(summary), refused_signals=refused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    path = root / "research/opportunities.sqlite3"
    path.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(path)
    try:
        print(json.dumps(replay(root, db, dt.datetime.now(dt.UTC))))
    finally:
        db.close()


if __name__ == "__main__":
    main()
