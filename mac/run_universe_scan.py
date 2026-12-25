"""
Nightly full-universe discovery batch.

Pipeline (order set by the honest ledger — fundamentals drive conviction,
technicals are the entry lens):

    universe.json  ->  fundamental pre-screen (ALL names)  ->  top N by
    pre-screen rank  ->  swing setup score (top N only)  ->  ranked cache

Writes data/universe_scan_cache.json with a timestamp; the scan_universe MCP
tool reads that cache and NEVER scans live. Respects yfinance throttling via
configurable chunk/sleep/retry (scanner_config). Enforces the no-fabrication
rule: a name with missing required fundamentals is recorded "unrankable" with
a reason, never a silently computed score.

Usage:
    python3 run_universe_scan.py --dry-run     # sample 25, estimate full run
    python3 run_universe_scan.py               # full nightly batch
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from datetime import datetime

import scanner_config as cfg
import universe as uni
import universe_screen as screen

FCACHE_DIR = cfg.DATA_DIR / "fundamentals_cache"
FCACHE_TTL_S = 20 * 3600            # re-use a name's fundamentals within ~a day


def _fcache_get(ticker: str) -> dict | None:
    p = FCACHE_DIR / f"{ticker}.json"
    try:
        if p.exists() and (time.time() - p.stat().st_mtime) < FCACHE_TTL_S:
            return json.loads(p.read_text())
    except Exception:
        pass
    return None


def _fcache_put(ticker: str, rec: dict) -> None:
    try:
        FCACHE_DIR.mkdir(parents=True, exist_ok=True)
        (FCACHE_DIR / f"{ticker}.json").write_text(json.dumps(rec, default=str))
    except Exception:
        pass


def _fetch_one(ticker: str, sector: str = "") -> dict | None:
    """Fundamentals for one name (cached), as a plain dict. One retry on failure.
    None means the fetch itself failed (network) — distinct from 'fetched but
    missing fields', which prescreen() will flag as unrankable with a reason."""
    cached = _fcache_get(ticker)
    if cached is not None:
        return cached
    import valuation as val
    for attempt in range(cfg.MAX_RETRIES_PER_NAME + 1):
        try:
            f = val.fetch_fundamentals(ticker)
            if f is not None:
                rec = asdict(f)
                rec["sector"] = sector
                _fcache_put(ticker, rec)
                return rec
        except Exception:
            pass
        if attempt < cfg.MAX_RETRIES_PER_NAME:
            time.sleep(cfg.FUNDAMENTAL_SLEEP_S * 2)
    return None


def fundamental_records(names: list[dict], sleep_s: float | None = None,
                        verbose: bool = True) -> tuple[list[dict], dict]:
    """Fetch fundamentals across the universe with throttle-safe pacing.
    Returns (records, stats). Applies the <MIN_MARKET_CAP exclusion here (where
    market cap is known). names: [{ticker, sector, ...}]."""
    sleep_s = cfg.FUNDAMENTAL_SLEEP_S if sleep_s is None else sleep_s
    records, fetch_fail, below_mktcap = [], 0, 0
    total = len(names)
    for i, n in enumerate(names, 1):
        tk, sec = n["ticker"], n.get("sector", "")
        rec = _fetch_one(tk, sec)
        if rec is None:
            fetch_fail += 1
        else:
            mc = rec.get("market_cap")
            if mc is not None and mc < cfg.MIN_MARKET_CAP:
                below_mktcap += 1
            else:
                records.append(rec)
        if sleep_s and _fcache_get(tk) is None:
            time.sleep(sleep_s)
        if verbose and i % cfg.FUNDAMENTAL_CHUNK == 0:
            print(f"    ...{i}/{total} fetched ({fetch_fail} failed)", file=sys.stderr)
    stats = {"attempted": total, "fetch_failures": fetch_fail,
             "excluded_below_mktcap": below_mktcap, "usable": len(records)}
    return records, stats


def _apply_setup_scores(rows: list[screen.PreScreenRow], top_n: int) -> dict:
    """Run the swing setup score on the pre-screen's top N names only (the entry
    lens / tiebreaker). Returns {ticker: {score,setup,rs,direction,sector_group}}."""
    ranked = sorted([r for r in rows if r.rankable and r.prescreen_score is not None],
                    key=lambda r: -r.prescreen_score)[:top_n]
    top_tickers = [r.ticker for r in ranked]
    if not top_tickers:
        return {}
    try:
        import swing_scanner as sc
        cands, _bias = sc.scan(watchlist=top_tickers, with_catalysts=0)
        return {c.ticker: {"setup_score": c.score, "setup_type": c.setup_type,
                           "rs": c.rel_strength, "direction": c.direction,
                           "sector_group": c.sector_group} for c in cands}
    except Exception as e:
        return {"_error": str(e)}


def run_scan(dry_run: bool = False, verbose: bool = True) -> dict:
    u = uni.load_universe(warn=True)
    if not u or not u.get("names"):
        return {"error": "no universe.json — run: python3 -c 'import universe; universe.build_universe()'"}
    if u.get("_stale_warning"):
        print(u["_stale_warning"], file=sys.stderr)

    names = u["names"]
    if dry_run:
        sample = names[:cfg.DRY_RUN_SAMPLE]
        t0 = time.time()
        _recs, stats = fundamental_records(sample, verbose=False)
        elapsed = time.time() - t0
        per = elapsed / max(len(sample), 1)
        full_n = len(names)
        est_s = per * full_n
        return {"dry_run": True, "sample_size": len(sample),
                "sample_elapsed_s": round(elapsed, 1),
                "per_name_s": round(per, 2),
                "full_universe_size": full_n,
                "est_api_calls_full": full_n,           # 1 fundamental fetch per name
                "est_runtime_min_full": round(est_s / 60, 1),
                "sample_stats": stats,
                "note": "yfinance is free (no billing tier); the cost is wall-clock + "
                        "throttle risk. Setup-score stage adds ~1 batched download."}

    t0 = time.time()
    records, fstats = fundamental_records(names, verbose=verbose)
    rows = screen.prescreen(records)
    setup = _apply_setup_scores(rows, cfg.SETUP_SCORE_TOP_N)

    out_rows = []
    for r in rows:
        d = asdict(r)
        s = setup.get(r.ticker, {})
        d.update({"setup_score": s.get("setup_score"), "setup_type": s.get("setup_type"),
                  "rs_vs_spy": s.get("rs"), "direction": s.get("direction")})
        out_rows.append(d)

    rankable = [r for r in rows if r.rankable]
    unrankable = [r for r in rows if not r.rankable]
    reason_counts: dict[str, int] = {}
    for r in unrankable:
        reason_counts[r.reason] = reason_counts.get(r.reason, 0) + 1

    blob = {
        "scanned_at": datetime.now().isoformat(timespec="seconds"),
        "universe_size": len(names), "universe_date": u.get("date"),
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "fundamental_stats": fstats,
        "rankable": len(rankable), "unrankable": len(unrankable),
        "unrankable_reasons": dict(sorted(reason_counts.items(), key=lambda x: -x[1])),
        "setup_scored": len([1 for v in setup.values() if isinstance(v, dict)]),
        "rows": out_rows,
    }
    cfg.SCAN_CACHE_FILE.parent.mkdir(exist_ok=True)
    cfg.SCAN_CACHE_FILE.write_text(json.dumps(blob, default=str, indent=2))
    return {k: v for k, v in blob.items() if k != "rows"}


def format_top(cache: dict, top_n: int = 25) -> str:
    """Pretty top-N table from a scan cache blob, sorted by PRE-SCREEN rank
    (setup score is the tiebreaker/entry lens, never the primary sort)."""
    rows = [r for r in cache.get("rows", [])
            if r.get("rankable") and r.get("prescreen_score") is not None]
    rows.sort(key=lambda r: (-(r["prescreen_score"]), -(r.get("setup_score") or 0)))
    L = [f"  UNIVERSE SCAN — {cache.get('rankable', 0)} rankable / "
         f"{cache.get('unrankable', 0)} unrankable  (scanned {cache.get('scanned_at', '?')})",
         f"  {'Tkr':<7}{'preRk':>6}{'rev':>7}{'fwdPE':>7}{'grw':>7}{'setup':>7}{'RS':>7}  {'setup_type':<20}sector"]
    for r in rows[:top_n]:
        rev = f"{r.get('eps_up') or 0}/{r.get('eps_down') or 0}"
        fpe = f"{r['fwd_pe']:.0f}" if r.get("fwd_pe") else "-"
        grw = f"{r['growth']:.0%}" if r.get("growth") is not None else "-"
        ss = f"{r['setup_score']:.0f}" if r.get("setup_score") is not None else "-"
        rs = f"{r['rs_vs_spy']:+.2f}" if r.get("rs_vs_spy") is not None else "-"
        L.append(f"  {r['ticker']:<7}{r['prescreen_score']:>6.1f}{rev:>7}{fpe:>7}{grw:>7}"
                 f"{ss:>7}{rs:>7}  {(r.get('setup_type') or '-'):<20}{r.get('sector', '')}")
    return "\n".join(L)


def main() -> int:
    dry = "--dry-run" in sys.argv
    res = run_scan(dry_run=dry)
    print(json.dumps(res, indent=2, default=str))
    if not dry and "error" not in res and cfg.SCAN_CACHE_FILE.exists():
        print("\n" + format_top(json.loads(cfg.SCAN_CACHE_FILE.read_text()), top_n=25))
    return 0 if "error" not in res else 1


if __name__ == "__main__":
    raise SystemExit(main())
