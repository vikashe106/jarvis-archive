"""Weekly review of every paper book: what happened, what failed, what to test next.

    python scripts/paper_review.py            # writes data/paper/reviews/review-YYYY-MM-DD.{json,md}

Run by the "JARVIS paper review" task every Friday after the close. It is the
feedback loop: everything the books record (trades, 5-minute history, refused
entries) is read back and summarised. It may do exactly two things on its own:

1. PAUSE a book's new entries when a failure line fixed in advance is crossed
   (writes PAUSED.json; the runner then only manages exits). Reducing risk
   needs no approval; resuming is the operator's call (delete the file).
2. PROPOSE hypotheses when a pattern in closed trades is large and consistent
   enough to be worth a proper test. It never registers, tunes or changes a
   strategy: a proposal goes through the registry and a held-out test first.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Failure lines, fixed before any review was run. Not to be tuned to results.
MAX_DRAWDOWN = 0.10          # account value 10% below its own peak
MIN_TRADES_FOR_VERDICT = 30  # below this the scorecard cannot condemn a book
MIN_GROUP = 15               # trades per side before a pattern becomes a proposal
#: Prior daily tracking error of a 7-10 name book vs SPY (docs/research/PAPER_TEST_DESIGN.md);
#: replaced by the observed value once MIN_DAYS_FOR_TE daily returns exist.
PRIOR_TE_DAILY = 0.0113
MIN_DAYS_FOR_TE = 20
Z_POWER = 1.96 + 0.84  # 5% two-sided, 80% power
ROUND_TRIP_BPS = 21.6        # project baseline cost; measured costs replace it only via E6
#: Exit reasons that are MANDATORY (risk rules) vs OPTIONAL (a ranking change).
#: Only optional turnover could be cut by a no-trade band (plan P2 #12).
MANDATORY = ("stop hit", "target hit", "time stop")
PAPER_WAIVED = ("strategy is SHADOW", "assurance reduced the size to zero",
                "decision assurance returned BLOCK")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _boot_diff(a: list[float], b: list[float], seed: int = 1, draws: int = 5000) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean() for _ in range(draws)]
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _reason(blockers: list[str]) -> str:
    real = [b for b in blockers if not b.startswith(PAPER_WAIVED)]
    if not real:
        return "paper-waived only"
    text = real[0]
    text = re.sub(r"[:(].*$", "", text.split(": ", 1)[1] if ": " in text else text).strip()
    return text[:80] or real[0][:80]


def review_book(name: str, root: Path, snap, since: dt.datetime) -> dict:
    history = snap.load_history(root)
    card, closed = snap.build_scorecard(root, history)
    out: dict = {"book": name, "closed_trades": card.n, "verdict": card.verdict}
    if history:
        values = np.array([h["value"] for h in history], float)
        peak = np.maximum.accumulate(values)
        out.update({
            "start": history[0]["ts"], "value": values[-1],
            "return_since_start": values[-1] / values[0] - 1,
            "max_drawdown": float((values / peak - 1).min()),
            "drawdown_now": float(values[-1] / peak[-1] - 1),
        })
        spy = [h["spy"] for h in history if h.get("spy")]
        if spy:
            out["spy_since_start"] = spy[-1] / spy[0] - 1
        week = [h for h in history if dt.datetime.fromisoformat(h["ts"]) >= since]
        if week:
            out["return_this_week"] = week[-1]["value"] / week[0]["value"] - 1
            ws = [h["spy"] for h in week if h.get("spy")]
            if ws:
                out["spy_this_week"] = ws[-1] / ws[0] - 1
    out["scorecard"] = {"win_rate": card.win_rate, "win_ci": card.win_rate_ci, "mean_r": card.mean_r,
                        "mean_r_ci": card.mean_r_ci, "mean_excess_vs_spy": card.mean_excess,
                        "beat_spy": card.beat_spy}

    # Exits: which barrier makes or loses money.
    by_exit: dict[str, list] = {}
    for t in closed:
        by_exit.setdefault(t.barrier, []).append(t)
    out["by_exit"] = {
        k: {"n": len(v), "mean_r": _mean([t.r_multiple for t in v]),
            "mean_excess_vs_spy": _mean([t.excess_vs_spy for t in v])}
        for k, v in sorted(by_exit.items())
    }
    # Turnover attribution (plan P2 #12): who is trading, and what it costs at
    # the real account size. A no-trade band can only save OPTIONAL turnover.
    closes = [e for e in _jsonl(root / "trades.jsonl") if e.get("event") == "close"]
    by_reason: dict[str, dict] = {}
    for e in closes:
        r = e.get("reason") or "unknown"
        kind = "mandatory" if r in MANDATORY else "optional"
        notional = float(e.get("qty") or 0) * float(e.get("exit") or 0)
        row = by_reason.setdefault(r, {"kind": kind, "n": 0, "notional": 0.0})
        row["n"] += 1
        row["notional"] += notional
    days = None
    if history:
        days = max(1.0, (dt.datetime.fromisoformat(history[-1]["ts"])
                         - dt.datetime.fromisoformat(history[0]["ts"])).total_seconds() / 86400)
    paper_nav = float(history[-1]["value"]) if history else None
    feas = [h.get("feasibility") for h in history if h.get("feasibility")]
    real_nav = feas[-1]["nav"] if feas else None
    optional = sum(v["notional"] for v in by_reason.values() if v["kind"] == "optional")
    total = sum(v["notional"] for v in by_reason.values())
    turnover = {"by_reason": by_reason, "closes": len(closes), "optional_share": (optional / total) if total else None}
    if days and paper_nav and total:
        # Each close is one round trip (the entry was the other half).
        annual = total / paper_nav * 365 / days
        turnover.update(annual_turnover_x=annual,
                        annual_cost_pct=annual * ROUND_TRIP_BPS / 1e4,
                        annual_optional_cost_pct=optional / paper_nav * 365 / days * ROUND_TRIP_BPS / 1e4)
        if real_nav:
            turnover["annual_cost_usd_real"] = turnover["annual_cost_pct"] * real_nav
            turnover["annual_optional_cost_usd_real"] = turnover["annual_optional_cost_pct"] * real_nav
        turnover["days_observed"] = days
    out["turnover"] = turnover
    out["power"] = power_view(history)

    # Refused entries this week, by the first non-waived reason.
    refusals = [r for r in _jsonl(root / "refusals.jsonl")
                if dt.datetime.fromisoformat(r["ts"]) >= since]
    reasons: dict[str, int] = {}
    for r in refusals:
        key = _reason(r.get("blockers") or [])
        reasons[key] = reasons.get(key, 0) + 1
    out["refused_this_week"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))

    # Candidate patterns: reported always, proposed only when big enough.
    proposals, patterns = [], []
    rs = [(t, t.r_multiple) for t in closed if t.r_multiple is not None]
    if rs:
        convs = [t.conviction for t, _ in rs if t.conviction is not None]
        if convs:
            mid = float(np.median(convs))
            hi = [r for t, r in rs if t.conviction is not None and t.conviction > mid]
            lo = [r for t, r in rs if t.conviction is not None and t.conviction <= mid]
            patterns.append(_pattern(f"conviction above vs at/below the median ({mid:.2f})", hi, lo, proposals,
                                     f"{name}: higher-conviction entries earn a different R than lower ones"))
        for barrier in by_exit:
            inside = [r for t, r in rs if t.barrier == barrier]
            rest = [r for t, r in rs if t.barrier != barrier]
            patterns.append(_pattern(f"trades exiting by '{barrier}' vs all others", inside, rest, proposals,
                                     f"{name}: the '{barrier}' exit changes outcomes"))
    feas = [h.get("feasibility") for h in history if h.get("feasibility")]
    if feas:
        out["feasibility_now"] = feas[-1]
        kept = [f["weight_kept"] for f in feas if f.get("weight_kept") is not None]
        out["weight_kept_avg"] = float(np.mean(kept)) if kept else None
    out["patterns"] = patterns
    out["proposals"] = proposals

    # The two pause lines.
    pause_reason = None
    if out.get("drawdown_now") is not None and out["drawdown_now"] <= -MAX_DRAWDOWN:
        pause_reason = f"drawdown {out['drawdown_now']:.1%} from peak (line {-MAX_DRAWDOWN:.0%})"
    ci = card.mean_r_ci
    if card.n >= MIN_TRADES_FOR_VERDICT and ci and ci[1] < 0:
        pause_reason = f"{card.n} closed trades, mean R CI {ci[0]:.2f}..{ci[1]:.2f} entirely below 0"
    pause_file = root / "PAUSED.json"
    out["paused"] = pause_file.exists()
    if pause_reason and not pause_file.exists():
        pause_file.write_text(json.dumps({"at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                          "reason": pause_reason, "by": "paper_review"}), encoding="utf-8")
        out["paused"] = True
        out["paused_now"] = pause_reason
    return out


def _daily(history: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Last snapshot per ET date: (dates, book value, SPY, invested fraction)."""
    import zoneinfo

    ny = zoneinfo.ZoneInfo("America/New_York")
    last: dict[str, dict] = {}
    for h in history:
        if h.get("value") and h.get("spy"):
            last[dt.datetime.fromisoformat(h["ts"]).astimezone(ny).date().isoformat()] = h
    days = sorted(last)
    v = np.array([last[d]["value"] for d in days], float)
    spy = np.array([last[d]["spy"] for d in days], float)
    inv = np.array([(last[d].get("invested") or 0) / last[d]["value"] for d in days], float)
    return days, v, spy, inv


def power_view(history: list[dict]) -> dict:
    """Paired daily excess over an exposure-matched SPY (yesterday's invested
    fraction x SPY's return; sandbox cash earns nothing), and what it would take
    to detect an edge at the observed tracking error."""
    days, v, spy, inv = _daily(history)
    out: dict = {"days": max(0, len(days) - 1)}
    if len(days) >= 2:
        rb, rs = v[1:] / v[:-1] - 1, spy[1:] / spy[:-1] - 1
        d = rb - inv[:-1] * rs
        out["mean_excess_daily"] = float(d.mean())
        if len(d) >= MIN_DAYS_FOR_TE:
            out["te_daily"] = float(d.std(ddof=1))
    te = out.get("te_daily", PRIOR_TE_DAILY)
    out["te_used"] = te
    out["te_source"] = "observed" if "te_daily" in out else "prior (docs/research/PAPER_TEST_DESIGN.md)"
    out["years_to_detect"] = {f"{e:.0%}": (Z_POWER * te / (e / 252)) ** 2 / 252 for e in (0.04, 0.10)}
    return out


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _pattern(label: str, a: list[float], b: list[float], proposals: list, claim: str) -> dict:
    row = {"pattern": label, "n": [len(a), len(b)]}
    if len(a) < MIN_GROUP or len(b) < MIN_GROUP:
        row["status"] = f"too few trades (need {MIN_GROUP} per side)"
        return row
    diff, lo, hi = _boot_diff(a, b)
    row.update({"diff_mean_r": diff, "ci": [lo, hi]})
    if lo > 0 or hi < 0:
        row["status"] = "consistent -> proposed"
        proposals.append({
            "claim": claim,
            "evidence": f"{label}: mean R difference {diff:+.2f} (95% CI {lo:+.2f}..{hi:+.2f}), n={len(a)}/{len(b)}",
            "next": "pre-register in hypothesis_registry.jsonl and test on history the paper book has not seen; "
                    "in-sample paper trades are where the idea came from, so they cannot confirm it",
        })
    else:
        row["status"] = "no consistent difference"
    return row


def render_md(rev: dict) -> str:
    def pct(x):
        return "n/a" if x is None else f"{x:+.2%}"

    lines = [f"# Paper review, week ending {rev['date']}", ""]
    h2h = rev.get("head_to_head") or {}
    if h2h.get("returns"):
        lines.append("**Head to head since " + (h2h.get("since") or "?")[:16] + ":** "
                     + ", ".join(f"{k} {pct(v)}" for k, v in h2h["returns"].items()))
        lines.append("")
    for b in rev["books"]:
        lines += [f"## {b['book']}", "",
                  f"- this week {pct(b.get('return_this_week'))} vs SPY {pct(b.get('spy_this_week'))}; "
                  f"since start {pct(b.get('return_since_start'))} vs SPY {pct(b.get('spy_since_start'))}",
                  f"- max drawdown {pct(b.get('max_drawdown'))}; now {pct(b.get('drawdown_now'))} from peak",
                  f"- closed trades {b['closed_trades']}: {b['verdict']}"]
        if b.get("paused_now"):
            lines.append(f"- **PAUSED this week:** {b['paused_now']} (exits continue; delete PAUSED.json to resume)")
        elif b.get("paused"):
            lines.append("- **paused** (from an earlier review)")
        fz = b.get("feasibility_now")
        if fz:
            lines.append(f"- at the real account size (${fz['nav']:,.0f}, whole shares): {fz['feasible']}/"
                         f"{fz['total']} positions buildable, {pct(fz.get('weight_kept'))} of invested weight kept"
                         + (f"; not buildable: {', '.join(fz['infeasible'])}" if fz["infeasible"] else ""))
        if b["by_exit"]:
            lines.append("- exits: " + "; ".join(
                f"{k} n={v['n']} R {v['mean_r']:+.2f}" if v["mean_r"] is not None else f"{k} n={v['n']}"
                for k, v in b["by_exit"].items()))
        pw = b.get("power") or {}
        if pw:
            yrs = pw.get("years_to_detect", {})
            lines.append(f"- can this test decide anything? {pw['days']} daily observations; tracking error "
                         f"{pw['te_used'] * 100:.2f}%/day ({pw['te_source']}); detecting a 10%/yr edge would take "
                         f"~{yrs.get('10%', 0):.0f} years, a 4%/yr edge ~{yrs.get('4%', 0):.0f} years. Read the P&L "
                         "as operational validation, not evidence of an edge.")
        t = b.get("turnover") or {}
        if t.get("closes"):
            parts = "; ".join(f"{r} x{v['n']} ({v['kind']})" for r, v in t["by_reason"].items())
            line = f"- turnover: {t['closes']} closed round trips ({parts})"
            if t.get("annual_cost_pct") is not None:
                line += (f"; annualised {t['annual_turnover_x']:.1f}x the book, cost ~{t['annual_cost_pct']:.2%}/yr"
                         f" at {ROUND_TRIP_BPS} bps, of which optional ~{t['annual_optional_cost_pct']:.2%}")
                if t.get("annual_cost_usd_real") is not None:
                    line += (f" (~${t['annual_cost_usd_real']:,.0f}/yr at the real account size, optional "
                             f"~${t['annual_optional_cost_usd_real']:,.0f})")
                if (t.get("days_observed") or 0) < 60:
                    line += f"; only {t['days_observed']:.0f} days observed, so the annualised figures are rough"
            lines.append(line)
        if b["refused_this_week"]:
            lines.append("- refused entries: " + "; ".join(f"{k} x{v}" for k, v in b["refused_this_week"].items()))
        for p in b["patterns"]:
            lines.append(f"- pattern: {p['pattern']}: {p['status']}")
        for p in b["proposals"]:
            lines.append(f"- **proposal:** {p['claim']}. {p['evidence']}. Next: {p['next']}.")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", type=Path, default=Path(r"C:\Users\you\jarvis\data"))
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()
    # Every data path in the package resolves through JARVIS_DATA_ROOT (jarvis/paths.py);
    # set it before any jarvis module is imported.
    os.environ.setdefault("JARVIS_DATA_ROOT", str(a.data_root))
    snap = _load("paper_snapshot")
    now = dt.datetime.now(dt.UTC)
    since = now - dt.timedelta(days=a.days)
    books = []
    for name in snap.SLEEVES:
        root = snap.sleeve_root(a.data_root, name)
        if root.exists():
            books.append(review_book(name, root, snap, since))
    rev = {"date": now.date().isoformat(), "generated": now.isoformat(timespec="seconds"),
           "window_days": a.days, "books": books,
           "rules": {"max_drawdown": MAX_DRAWDOWN, "min_trades_for_verdict": MIN_TRADES_FOR_VERDICT,
                     "min_group_for_proposal": MIN_GROUP}}
    # Head to head: same window for every book, from the youngest book's start.
    starts = [dt.datetime.fromisoformat(b["start"]) for b in books if b.get("start")]
    if starts:
        t0 = max(starts)
        ret = {}
        for name in snap.SLEEVES:
            root = snap.sleeve_root(a.data_root, name)
            h = [x for x in snap.load_history(root) if dt.datetime.fromisoformat(x["ts"]) >= t0] if root.exists() else []
            if h:
                ret[name] = h[-1]["value"] / h[0]["value"] - 1
                if name == "apex":
                    s = [x["spy"] for x in h if x.get("spy")]
                    if s:
                        ret["spy"] = s[-1] / s[0] - 1
        rev["head_to_head"] = {"since": t0.isoformat(), "returns": ret}
    out = a.data_root / "paper" / "reviews"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"review-{rev['date']}.json").write_text(json.dumps(rev, indent=1, default=str), encoding="utf-8")
    (out / f"review-{rev['date']}.md").write_text(render_md(rev), encoding="utf-8")
    (out / "latest.json").write_text(json.dumps(rev, indent=1, default=str), encoding="utf-8")
    print(render_md(rev))
    from jarvis.heartbeat import beat

    beat("paper_review", ok=True, note=f"{len(books)} books")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
