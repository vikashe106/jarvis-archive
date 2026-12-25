"""Exploratory daily-bar outcomes for assignments, refusals and suppressions."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from jarvis.core.clock import next_trading_day, regular_session_window, to_et
from jarvis.research.opportunities import instant, replay
from jarvis.research.swing_book import COST_PER_SIDE
from jarvis.storage.bars import BarRepository, apply_close_factor, split_adjust

HORIZONS = (1, 2, 5, 10, 20)
MODEL = "next-open-5m-close-v1"


def sessions(stamp):
    ready = stamp + dt.timedelta(minutes=5)
    day = to_et(ready).date()
    window = regular_session_window(day)
    if not window or window.start < ready:
        day = next_trading_day(day)
    days = [day]
    while len(days) < max(HORIZONS):
        days.append(next_trading_day(days[-1]))
    return days


def measure(raw, days):
    """One initial share. Dividends are cash, with no entitlement on entry."""
    if raw.empty or raw.date.tolist() != days:
        return None
    prices = raw[["open", "high", "low", "close"]].to_numpy(dtype=float)
    factors = raw.split_factor.fillna(1).to_numpy(dtype=float)
    if (not np.isfinite(prices).all() or (prices <= 0).any() or (prices == 999999.9999).any()
            or not np.isfinite(factors).all() or (factors <= 0).any()
            or (prices[:, 1] < prices.max(axis=1)).any() or (prices[:, 2] > prices.min(axis=1)).any()):
        return None
    frame = apply_close_factor(raw.assign(adj_close=split_adjust(raw)))
    cash = (raw.div_cash.fillna(0) * frame.close / raw.close).to_numpy(dtype=float)
    cash[0] = 0
    if not np.isfinite(cash).all() or (cash < 0).any():
        return None
    cash = cash.cumsum()
    cost = COST_PER_SIDE
    paid = float(frame.open.iloc[0]) * (1 + cost)

    def net(column):
        return (column.to_numpy(dtype=float) * (1 - cost) + cash) / paid - 1

    return dict(net=float(net(frame.close)[-1]), worst=float(net(frame.low).min()),
                best=float(net(frame.high).max()), entry_open=float(raw.open.iloc[0]),
                exit_close=float(raw.close.iloc[-1]))


def blocker(text):
    for fragment, label in (
        ("strategy is SHADOW", "shadow_status"),
        ("quote is stale", "stale_quote"),
        ("drawdown_limit", "drawdown"),
        ("net edge ", "cost_or_edge"),
        (" spread ", "spread"),
        ("scheduled earnings", "earnings"),
    ):
        if fragment in text:
            return label
    return text.split(":")[0]


def decisions(db, study, now):
    first = {}
    query = """SELECT a.event_id, a.category, a.payload, e.payload
               FROM observations a JOIN observations e ON e.study=a.study
               AND e.observation='event/' || a.event_id
               WHERE a.study=? AND a.category IN ('refusal','suppressed','intake')"""
    for sid, kind, data, event in db.execute(query, (study,)):
        row = json.loads(data)
        if kind == "refusal":
            group = row["sleeve"]
            at, reasons = instant(row["ts"]), row["blockers"]
        elif kind == "intake":
            # Intent to observe. Neither cohort depends on later fills or refusals.
            at = instant(row["at"])
            if at <= now:
                delayed = instant(row["control_slot"])
                if delayed <= at:
                    raise ValueError("Control predates assignment")
                symbol = json.loads(event)["symbol"]
                first["assigned", sid] = at, symbol, []
                first["delayed", sid] = delayed, symbol, []
            continue
        else:
            group = "suppressed"
            at, reasons = instant(row["at"]), [row["reason"]]
        key = (group, sid)
        if at <= now and (key not in first or at < first[key][0]):
            first[key] = at, json.loads(event)["symbol"], reasons
    return first


def track(db, study, repo, now, *, source="ledger"):
    if now.tzinfo is None:
        raise ValueError("UTC offset required")
    groups = defaultdict(lambda: defaultdict(Counter))
    reasons = defaultdict(Counter)
    dates = defaultdict(Counter)
    results = defaultdict(list)
    by_reason = defaultdict(list)
    reason_stats = defaultdict(dict)
    pairs = defaultdict(dict)

    @lru_cache(maxsize=512)
    def outcome(symbol, start, end):
        if not re.fullmatch(r"[A-Z][A-Z.\-]{0,9}", symbol):
            return None
        days = sessions_by_start[start]
        return measure(repo.read(symbol, start, end, adjustment="none"), days[:days.index(end) + 1])

    sessions_by_start = {}
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS forward_outcomes(
            study TEXT, model TEXT, cohort TEXT, event_id TEXT, horizon INTEGER,
            recorded_at TEXT, payload TEXT,
            PRIMARY KEY(study, model, cohort, event_id, horizon))""")
        db.execute("BEGIN IMMEDIATE")
        for (group, sid), (stamp, symbol, blockers) in decisions(db, study, now).items():
            days = sessions(stamp)
            sessions_by_start[days[0]] = days
            dates[group][str(days[0])] += 1
            labels = {blocker(v) for v in blockers}
            reasons[group].update(labels)
            for h in HORIZONS:
                end = days[h - 1]
                counts = groups[group][h]
                if regular_session_window(end).end >= now:
                    counts["pending"] += 1
                    continue
                stock = outcome(symbol, days[0], end)
                spy = outcome("SPY", days[0], end)
                if stock is None or spy is None:
                    counts["missing_stock" if stock is None else "missing_spy"] += 1
                    continue
                payload = json.dumps(dict(symbol=symbol, decision=stamp.isoformat(), reasons=blockers,
                                          start=str(days[0]), end=str(end), stock=stock, spy=spy,
                                          cost_per_side=COST_PER_SIDE, excess=stock["net"] - spy["net"]),
                                     sort_keys=True, allow_nan=False)
                key = (study, MODEL, group, sid, h)
                prior = db.execute("""SELECT payload FROM forward_outcomes
                    WHERE study=? AND model=? AND cohort=? AND event_id=? AND horizon=?""", key).fetchone()
                if prior and prior[0] != payload:
                    raise ValueError("Changed historical outcome, investigate before versioning")
                if not prior:
                    db.execute("INSERT INTO forward_outcomes VALUES(?,?,?,?,?,?,?)",
                               (*key, now.isoformat(), payload))
                counts["measured"] += 1
                pair = [stock["net"], stock["net"] - spy["net"]]
                results[group, h].append(pair)
                if group in ("assigned", "delayed"):
                    pairs[sid, h][group] = pair
                for label in labels:
                    by_reason[group, h, label].append(pair)
        for (group, h, label), values in by_reason.items():
            net, excess = np.mean(values, axis=0)
            reason_stats[group].setdefault(h, {})[label] = dict(
                measured=len(values), mean_net=float(net), mean_vs_spy=float(excess))
        for (group, h), values in results.items():
            net, excess = np.mean(values, axis=0)
            groups[group][h].update(dict(mean_net=float(net), mean_vs_spy=float(excess)))
        from jarvis.apex.catalyst_paper import CatalystPolicy, entry_feasibility
        from jarvis.risk.policy import RiskPolicy

        baseline = RiskPolicy.load()
        policy = CatalystPolicy()
        paired = {}
        for h in HORIZONS:
            diffs = [np.subtract(p["assigned"], p["delayed"]) for (_, horizon), p in pairs.items()
                     if horizon == h and len(p) == 2]
            paired[h] = dict(complete=len(diffs), assigned=sum(dates["assigned"].values()),
                             mean_net_difference=float(np.mean(diffs, axis=0)[0]) if diffs else None,
                             mean_excess_difference=float(np.mean(diffs, axis=0)[1]) if diffs else None)
        report = dict(model=MODEL, study=study, source=source, as_of=now.isoformat(), entry_sessions=dates,
                      standard_policy=dict(gross_assumption_bps=float(policy.assumed_edge_bps),
                                           required_net_bps=float(baseline.per_trade.min_expected_edge_bps),
                                           structural_blocks=entry_feasibility(policy, baseline)),
                      exploratory_equal_horizon_pairs=paired,
                      first_blockers=reasons, horizons=groups, measured_by_blocker=reason_stats,
                      basis="Exploratory next-open outcomes. Overlapping cohorts. No fills or registered verdict.",
                      cost_per_side=COST_PER_SIDE)
        db.execute("""CREATE TABLE IF NOT EXISTS outcome_reports(
            study TEXT, model TEXT, as_of TEXT, report TEXT, PRIMARY KEY(study,model,as_of))""")
        db.execute("INSERT OR IGNORE INTO outcome_reports VALUES(?,?,?,?)",
                   (study, MODEL, now.isoformat(), json.dumps(report, allow_nan=False)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--saved-study", help="Explicit existing ledger study ID. No current paper refresh.")
    args = parser.parse_args()
    root = args.root
    now = dt.datetime.now(dt.UTC)
    path = root / "research/opportunities.sqlite3"
    path.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(path)
    try:
        if args.saved_study:
            study = args.saved_study
            last = db.execute("SELECT MAX(recorded_at) FROM observations WHERE study=? AND category='intake'",
                              (study,)).fetchone()[0]
            if not last:
                raise ValueError("No saved assignments for study")
            source = f"Saved only. Last recorded intake {last}. Current paper state unchecked."
        else:
            replay(root, db, now)
            config = json.loads((root / "paper/catalyst/experiment.json").read_bytes())
            study = config["hypothesis"] + "/" + config["start"]
            source = "Reconciled paper replay"
        print(json.dumps(track(db, study, BarRepository(root / "historical"), now, source=source), indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
