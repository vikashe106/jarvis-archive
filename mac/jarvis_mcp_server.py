"""
Jarvis MCP server — exposes the Jarvis research stack to Claude Desktop.

READ-ONLY / RESEARCH ONLY. This server deliberately exposes NO order-placement,
no broker writes, no account mutation. Execution stays in Claude Code behind the
human-approval gates (sandbox_executor + the `CONFIRM ...` phrases) and is never
reachable from here. That separation is intentional: Desktop = analyze & decide,
Claude Code = execute with approval.

Every tool wraps an existing Jarvis module's high-level function and returns the
same formatted report you'd get from its CLI, so Desktop and Claude Code give
identical answers. The honest-verdict discipline is unchanged — no tool claims
validated entry alpha; revisions are current-snapshot; insider is context only.

Launch (configured in claude_desktop_config.json):
    /opt/anaconda3/bin/python3 /Users/you/jarvis_mcp_server.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Jarvis modules live flat in the home dir; make them importable regardless of cwd.
JARVIS_DIR = Path(__file__).resolve().parent
if str(JARVIS_DIR) not in sys.path:
    sys.path.insert(0, str(JARVIS_DIR))


def _load_env(path: Path = JARVIS_DIR / ".jarvis.env") -> None:
    """Load KEY=VALUE lines from ~/.jarvis.env into os.environ (no dependency).
    Keeps API keys out of the Desktop config file."""
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    except Exception:
        pass


_load_env()

try:  # mcp 2.x (the version requirements.txt pins)
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

mcp = FastMCP("jarvis")

SAFETY = ("Jarvis research (read-only). No orders are placed from here — "
          "execution is gated in Claude Code. No validated entry alpha exists; "
          "single-name entry timing is LOW confidence by design.")


def _safe(fn) -> str:
    """Run a report function, returning its text or a clean error string."""
    try:
        out = fn()
        return out if isinstance(out, str) else str(out)
    except Exception as e:
        return f"⚠ Jarvis tool error: {type(e).__name__}: {e}"


WEEKLY_STATE = Path.home() / ".weekly_state.json"
RESEARCH_LEDGER = JARVIS_DIR.parent / "research_ledger.jsonl"
if not RESEARCH_LEDGER.is_file():
    RESEARCH_LEDGER = JARVIS_DIR / "research_ledger.jsonl"
STALE_WARN_HOURS = 24.0


def _file_age_str(path: Path) -> str:
    import time
    if not path.exists():
        return "MISSING"
    age_s = time.time() - path.stat().st_mtime
    if age_s < 3600:
        return f"{age_s/60:.0f} min ago"
    if age_s < 86400:
        return f"{age_s/3600:.1f} hr ago"
    return f"{age_s/86400:.1f} days ago"


def _staleness_warning(path: Path, warn_hours: float = STALE_WARN_HOURS) -> str | None:
    """Never silently trust a synced snapshot. Desktop has no live broker access
    by design, so every tool reading a snapshot file must say how old it is."""
    import time
    if not path.exists():
        return f"⚠ {path.name} does not exist — no synced account data. Ask Claude Code to sync first."
    age_h = (time.time() - path.stat().st_mtime) / 3600
    if age_h > warn_hours:
        return (f"⚠ STALE — {path.name} last synced {_file_age_str(path)} "
                f"(>{warn_hours:.0f}h old). Ask Claude Code to refresh live "
                f"account state before trusting sizing/exposure numbers here.")
    return None


# --------------------------------------------------------------------------- #
# Market / regime
# --------------------------------------------------------------------------- #
@mcp.tool()
def market_regime() -> str:
    """Current market regime: SPY/QQQ/IWM trend, VIX, breadth, yield curve, and
    long/aggressive/2x permissions. Run this first — it gates everything."""
    def go():
        import market_bias as mb
        return mb.format_bias(mb.fetch())
    return _safe(go)


# --------------------------------------------------------------------------- #
# Single-stock full evaluation (the standing "evaluate a stock" tool)
# --------------------------------------------------------------------------- #
@mcp.tool()
def evaluate_stock(ticker: str, bankroll: float | None = None,
                   profile: str | None = None) -> str:
    """FULL-stack evaluation of one ticker: regime + fundamentals + DCF
    valuation-risk + earnings revisions + insider + swing setup + risk-budget
    sizing, synthesized into one honest verdict. This is the whole stack, not a
    subset. bankroll/profile optional (defaults to live account + active profile)."""
    def go():
        import evaluate_stock as es
        return es.format_report(es.evaluate(ticker.upper().strip(), bankroll, profile))
    return _safe(go)


# --------------------------------------------------------------------------- #
# Broad discovery / scan
# --------------------------------------------------------------------------- #
@mcp.tool()
def scan_market(tickers: list[str] | None = None, top_n: int = 15) -> str:
    """Rank candidates by the Swing Setup Score (regime/sector/momentum/rel-
    strength/volume/entry/catalyst/R:R). Pass a ticker list, or omit for the
    default liquid watchlist. NOTE: the score ranks SETUP quality — it is NOT
    proven return alpha (see the honest ledger)."""
    def go():
        import swing_scanner as sc
        wl = [t.upper().strip() for t in tickers] if tickers else None
        cands, _bias = sc.scan(watchlist=wl, with_catalysts=0)
        return sc.format_scan(cands, top=top_n)
    return _safe(go)


# --------------------------------------------------------------------------- #
# Trade proposal (risk-defined; NO execution)
# --------------------------------------------------------------------------- #
@mcp.tool()
def trade_proposal(ticker: str, bankroll: float | None = None,
                   profile: str | None = None) -> str:
    """Risk-defined trade proposal for one ticker: entry zone, stop, targets,
    R:R, risk-based size, do-not-buy-above, what invalidates it, and the live
    open-risk + circuit-breaker gates. Proposal only — NEVER places an order."""
    def go():
        import swing_scanner as sc
        import swing_config as scfg
        import trade_proposal as tp
        prof = scfg.SWING_PROFILES.get(profile) if profile else None
        cands, bias = sc.scan(watchlist=[ticker.upper().strip()], with_catalysts=1)
        if not cands:
            return f"No usable data for {ticker.upper()} (delisted or thin history)."
        p, _, _ = tp.assess_candidate(cands[0], bankroll, prof, bias.bias)
        if bankroll is not None or p.capital_source == "UNKNOWN":
            return tp.format_proposal(p) + f"\n\n{SAFETY}"
        try:
            import swing_journal as sj
            sj.log_proposal(p, catalyst_flags="via Claude Desktop")
        except Exception:
            pass  # journal is accountability, never blocks the answer
        return tp.format_proposal(p) + f"\n\n{SAFETY}"
    return _safe(go)


# --------------------------------------------------------------------------- #
# Valuation / DCF
# --------------------------------------------------------------------------- #
@mcp.tool()
def valuation(ticker: str) -> str:
    """Fundamentals + heuristic context: P/E, PEG, margins, ROE, growth, debt,
    analyst target, and the one factor-backed line (EPS-revision momentum)."""
    def go():
        import valuation as val
        f = val.fetch_fundamentals(ticker.upper().strip(), realtime=True)
        if f is None:
            return f"Fundamentals unavailable for {ticker.upper()}."
        return val.format_fundamentals(f)
    return _safe(go)


@mcp.tool()
def realtime_price(ticker: str) -> str:
    """Live current price for one ticker, from the PAID real-time Webull feed
    when available (falls back to delayed yfinance and says so). Use when you
    need the price right now — e.g. to check a level intraday."""
    def go():
        import price_source
        rp = price_source.current_price(ticker.upper().strip())
        if rp.price is None:
            return f"{rp.ticker}: price unavailable (both Webull and yfinance failed)."
        return f"{rp.ticker}: ${rp.price:,.2f}  [{rp.freshness}]  as of {rp.as_of}"
    return _safe(go)


@mcp.tool()
def dcf_valuation_risk(ticker: str) -> str:
    """Two-stage DCF + reverse-DCF as VALUATION-RISK context (not a target
    price): margin of safety, implied growth vs analysts, priced-for-perfection
    flag, and a position-size cap. Refuses a fake number on negative FCF."""
    def go():
        import valuation as val
        import dcf
        f = val.fetch_fundamentals(ticker.upper().strip())
        if f is None:
            return f"Fundamentals unavailable for {ticker.upper()}."
        return dcf.format_valuation_risk(dcf.valuation_risk_report(f))
    return _safe(go)


# --------------------------------------------------------------------------- #
# Signals (context only — not triggers)
# --------------------------------------------------------------------------- #
@mcp.tool()
def revision_momentum(ticker: str) -> str:
    """Earnings estimate-revision / SUE / PEAD snapshot. CONTEXT only —
    current-snapshot, not point-in-time; cannot independently justify a trade."""
    def go():
        import earnings_revision_engine as ere
        return ere.format_signal(ere.analyze(ticker.upper().strip()))
    return _safe(go)


@mcp.tool()
def insider_activity(ticker: str) -> str:
    """SEC Form 4 open-market insider BUYING (>=$25k). Watchlist context ONLY —
    rejected as a tradable trigger after realistic costs + survivorship."""
    def go():
        import insider_signal as ins
        return ins.format_signal(ins.analyze(ticker.upper().strip()))
    return _safe(go)


# --------------------------------------------------------------------------- #
# Portfolio structure
# --------------------------------------------------------------------------- #
@mcp.tool()
def core_satellite_status(total_equity: float, core_value: float) -> str:
    """80/20 (or your set) core/satellite check: VOO core drift vs the 5/25
    band + the satellite bankroll available for active sizing."""
    def go():
        import sandbox_core as scc
        return scc.format_core_status(total_equity, core_value)
    return _safe(go)


@mcp.tool()
def portfolio_review() -> str:
    """Whole-portfolio snapshot: holdings, weights, unrealized P/L, sector
    concentration flags, regime overlay, and open-risk aggregation. Reads the
    last snapshot Claude Code synced from the live broker (Desktop has no
    broker access by design) and REPORTS ITS AGE — treat a stale warning as a
    hard signal to get a fresh sync before trusting any number here."""
    def go():
        import json
        if not WEEKLY_STATE.exists():
            return "No synced account state found. Ask Claude Code to sync live state first."
        state = json.loads(WEEKLY_STATE.read_text())
        lines = [f"PORTFOLIO SNAPSHOT — synced {state.get('as_of', '?')} "
                f"({_file_age_str(WEEKLY_STATE)})"]
        warn = _staleness_warning(WEEKLY_STATE)
        if warn:
            lines.append(warn)
        lines.append(f"Account {state.get('account', '?')}: equity "
                    f"${state.get('equity', 0):,.2f}  cash ${state.get('cash', 0):,.2f}")
        positions = state.get("positions", [])
        if positions:
            lines.append("Holdings (live-marked where the Webull feed answers):")
            import price_source
            for p in sorted(positions, key=lambda x: -x.get("value", 0)):
                stop_txt = f"stop ${p['stop']:.2f}" if p.get("stop") else "NO STOP"
                shares = p.get("shares", 0)
                rp = price_source.current_price(p["ticker"])
                if rp.price is not None:
                    live_val = shares * rp.price
                    src = "RT" if rp.source == "webull" else "dly"
                    mark = f"${rp.price:.2f}[{src}] = ${live_val:.2f}"
                else:
                    mark = f"${p.get('price', 0):.2f}(synced) = ${p.get('value', 0):.2f}"
                lines.append(f"  {p['ticker']:<6} {shares:.4f} sh @ {mark} "
                            f"({p.get('weight', 0):.1%})  {stop_txt}")
        else:
            lines.append("No open equity positions in the synced snapshot.")
        try:
            import terminal as tm
            import swing_config as scfg
            if positions:
                eqp = [{"ticker": p["ticker"], "value": p.get("value", 0)} for p in positions]
                conc = tm.sector_concentration(eqp, lambda t: scfg.SECTOR_GROUP.get(t), threshold=0.40)
                if conc["flags"]:
                    lines.append("Risk flags:")
                    lines += [f"  ⚠ {f}" for f in conc["flags"]]
        except Exception:
            pass
        try:
            import market_bias as mb
            b = mb.fetch()
            lines.append(f"Regime: {b.bias} "
                        f"(long {'ok' if b.bias in ('bullish', 'neutral') else 'reduced'})")
        except Exception:
            pass
        try:
            import open_risk as orisk
            lines.append(orisk.format_state(orisk.from_robinhood_export(state.get("equity", 0))))
        except Exception:
            pass
        return "\n".join(lines)
    return _safe(go)


@mcp.tool()
def position_exit_check(ticker: str, entry: float | None = None, stop: float | None = None,
                        target1: float | None = None, target2: float | None = None) -> str:
    """Hold/trim/exit guidance for one holding: live price, ATR, peak-since-
    entry, and a protective-stop suggestion. Pass entry+stop (or omit to try
    sourcing them from the last synced snapshot) for a full disciplined review.
    NEVER widens a stop on a loser."""
    def go():
        import json
        import position_review as pr
        import terminal as tm
        tk = ticker.upper().strip()
        e, s, fractional = entry, stop, False
        if (e is None or s is None) and WEEKLY_STATE.exists():
            st = json.loads(WEEKLY_STATE.read_text())
            match = next((p for p in st.get("positions", []) if p["ticker"] == tk), None)
            if match:
                e = e if e is not None else match.get("cost_basis")
                s = s if s is not None else match.get("stop")
                fractional = abs(match.get("shares", 0) % 1) > 0.001
        ctx = pr.fetch_position_context(tk)
        if not ctx:
            return f"Could not fetch live price/ATR context for {tk}."
        lines = [f"{tk}: current ${ctx['current']:.2f}  ATR {ctx.get('atr')}  "
                f"peak-since-entry {ctx.get('peak_price')}"]
        if e is None or s is None:
            sugg = tm.suggest_stop(tk)
            if sugg:
                stop_px, _atr, cur, riskpct = sugg
                lines.append(f"No entry/stop on file — suggested protective stop "
                            f"${stop_px:.2f} (-{riskpct:.0%} from ${cur:.2f}, 1.5xATR). "
                            f"Pass entry+stop (+targets) for a full review.")
            else:
                lines.append("No entry/stop on file and a stop suggestion couldn't be computed.")
            return "\n".join(lines)
        ps = pr.PositionState(tk, entry=e, current=ctx["current"], stop=s,
                              target1=target1 or 0.0, target2=target2 or 0.0,
                              days_in_trade=0, time_stop_days=30, market_bias="neutral",
                              momentum_ok=True, rel_strength_ok=True, atr=ctx.get("atr"),
                              peak_price=ctx.get("peak_price"), fractional=fractional)
        lines.append(pr.format_review(pr.review(ps)))
        return "\n".join(lines)
    return _safe(go)


@mcp.tool()
def stress_test_portfolio(weights: dict[str, float] | None = None) -> str:
    """Replay a set of target weights (or the last synced live portfolio's
    weights, if omitted) through real historical crisis windows (2008 GFC,
    2018 Q4, 2020 COVID, 2022 rate shock, 2025-26 recent): total return, max
    drawdown, vol, Sharpe, recovery time. Short-history tickers are swapped for
    documented proxies (labeled) so the same weights can be replayed to 2008."""
    def go():
        import json
        import stress_test as st
        w = weights
        if not w:
            if not WEEKLY_STATE.exists():
                return "No weights given and no synced state to derive them from."
            state = json.loads(WEEKLY_STATE.read_text())
            positions = state.get("positions", [])
            if not positions:
                return "Synced snapshot has no open positions to stress-test."
            w = {p["ticker"]: p["weight"] for p in positions if p.get("weight")}
        tot = sum(w.values()) or 1.0
        w = {k: v / tot for k, v in w.items()}
        proxied, notes = st.resolve_universe(w)
        px = st.download(list(proxied.keys()))
        wealth = st.portfolio_series(px, proxied)
        lines = [f"STRESS TEST — weights: " +
                ", ".join(f"{k} {v:.0%}" for k, v in sorted(w.items(), key=lambda x: -x[1]))]
        if notes:
            lines.append("Proxies used (short-history tickers, economically similar not identical): "
                        + ", ".join(f"{p}={orig}" for p, orig in notes.items()))
        for name, start, end in st.CRISES:
            m = st.window_metrics(wealth, start, end)
            if m is None:
                lines.append(f"  {name:<18} insufficient data")
                continue
            lines.append(f"  {name:<18} total {m['total']:+.1%}  maxDD {m['max_dd']:+.1%}  "
                        f"vol {m['vol']:.1%}  Sharpe {m['sharpe']:.2f}  recovery {m['recovery']}")
        return "\n".join(lines)
    return _safe(go)


@mcp.tool()
def check_hypothesis(query: str) -> str:
    """Search research_ledger.jsonl for prior findings matching `query` (e.g.
    'insider', 'revision momentum', 'PEAD') so a claim gets checked against
    what was ACTUALLY tested and found, not re-litigated from scratch or from
    the model's general knowledge. Returns 'no matching research' if nothing
    was ever tested — that's a real answer, not a failure."""
    def go():
        import json
        if not RESEARCH_LEDGER.exists():
            return "research_ledger.jsonl not found — nothing has been logged yet."
        q = query.lower().strip()
        hits = []
        corrections = {}
        affected = set()
        for number, line in enumerate(RESEARCH_LEDGER.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                return f"Incomplete ledger at line {number}. Research status UNKNOWN."
            if e.get("entry_type") == "correction_link":
                if e.get("corrects"):
                    corrections[e["corrects"]["line"]] = e["source"]["line"]
                affected.update(e.get("affected_trials", []))
            hay = " ".join(str(e.get(k, "")) for k in
                          ("hypothesis_id", "hypothesis_name", "hypothesis", "strategy_id",
                           "entry_type", "notes", "affected_trials")).lower()
            if q in hay:
                hits.append((number, e, hay))
        if not hits:
            return (f"No matching research found for '{query}'. Treat this as UNTESTED, "
                    f"not proven — don't assume it works just because nothing rejected it.")
        lines = [f"{len(hits)} matching research-ledger entr{'y' if len(hits)==1 else 'ies'} "
                f"for '{query}':"]
        for number, e, hay in hits[-5:]:
            verdict = e.get("verdict", "no recorded verdict")
            if number in corrections:
                verdict = f"SUPERSEDED by entry {corrections[number]}"
            elif e.get("entry_type") not in ("audit", "correction_link") and any(
                    h.lower() in hay for h in affected):
                verdict = "split bias flagged by entry 56, historical verdict withheld"
            elif "passed_final_exam" in e:
                verdict = f"historical exam pass={e['passed_final_exam']}"
            stamp = (e.get("timestamp") or e.get("ts") or "?")[:10]
            name = e.get("hypothesis") or e.get("hypothesis_name") or e.get("entry_type")
            lines.append(f"  [#{number} {stamp}] {name} — {verdict}")
            if "passed_final_exam" in e:
                lines.append(f"    adopted={e.get('adopted')}, after_cost={e.get('excess_after_cost')}, "
                             f"p={e.get('p_bootstrap')}, cells_tested={e.get('cells_tested')}")
            # Historical package notes may include dated personal balances.
            if e.get("notes") and ("ts" in e or e.get("entry_type") == "correction_link"):
                lines.append(f"    {e['notes']}")
        return "\n".join(lines)
    return _safe(go)


@mcp.tool()
def scan_universe(min_score: float | None = None, sector: str | None = None,
                  top_n: int = 50) -> str:
    """Discovery scan across the full S&P 1500 investable universe, read from the
    NIGHTLY CACHED batch (never scans live in-conversation — a live full scan is
    ~30-45 min). Ranked by the FUNDAMENTAL pre-screen (valuation + revision
    breadth + quality); the swing setup score is the entry-lens tiebreaker, not
    the primary rank. Reports cache age and labels results STALE past 24h.
    Filter by min_score (pre-screen) and/or sector."""
    def go():
        import json
        import scanner_config as cfg
        import run_universe_scan as rus
        if not cfg.SCAN_CACHE_FILE.exists():
            return ("No universe scan cache yet. Run the nightly batch in Claude Code:\n"
                    "  python3 run_universe_scan.py --dry-run   (estimate first)\n"
                    "  python3 run_universe_scan.py             (full ~30-45 min run)")
        cache = json.loads(cfg.SCAN_CACHE_FILE.read_text())
        header = [f"Scan cached {cache.get('scanned_at', '?')} ({_file_age_str(cfg.SCAN_CACHE_FILE)})"]
        w = _staleness_warning(cfg.SCAN_CACHE_FILE)
        if w:
            header.append(w)
        rows = [r for r in cache.get("rows", [])
                if r.get("rankable") and r.get("prescreen_score") is not None]
        if min_score is not None:
            rows = [r for r in rows if r["prescreen_score"] >= min_score]
        if sector:
            s = sector.lower()
            rows = [r for r in rows if s in str(r.get("sector", "")).lower()]
        cache_view = dict(cache)
        cache_view["rows"] = rows
        return "\n".join(header) + "\n" + rus.format_top(cache_view, top_n=top_n)
    return _safe(go)


@mcp.tool()
def honest_ledger() -> str:
    """The standing honest-verdict ledger — what Jarvis has PROVEN doesn't work,
    so no analysis silently re-litigates it."""
    def _universe_footer() -> str:
        try:
            import json
            import scanner_config as cfg
            if cfg.UNIVERSE_FILE.exists():
                u = json.loads(cfg.UNIVERSE_FILE.read_text())
                line = f"\n  SCAN UNIVERSE: {u.get('count', '?')} investable names (S&P 1500, built {u.get('date', '?')})"
                if cfg.SCAN_CACHE_FILE.exists():
                    c = json.loads(cfg.SCAN_CACHE_FILE.read_text())
                    line += f"; last discovery scan {c.get('scanned_at', '?')} ({_file_age_str(cfg.SCAN_CACHE_FILE)})"
                return line
        except Exception:
            pass
        return "\n  SCAN UNIVERSE: not yet built (run run_universe_scan.py)."
    return _ledger_body() + _universe_footer()


def _ledger_body() -> str:
    return (
        "JARVIS HONEST-VERDICT LEDGER (enforced):\n"
        "  • No technical-entry signal (breakout/momentum/RSI/MACD) beats SPY/QQQ "
        "out-of-sample after costs (frozen final_exam_backtest).\n"
        "  • Insider open-market buying = watchlist context ONLY, not a trigger "
        "(rejected after liquidity costs + survivorship).\n"
        "  • PEAD / post-earnings drift = dead (statistically zero).\n"
        "  • Revision momentum (AV EARNINGS_ESTIMATES) = near-miss, NOT adopted "
        "(p=0.049, CI touches zero).\n"
        "  • Only validated edge = the bull-regime grace-window EXIT rule (risk "
        "management, not entry alpha). Trailing stops are regime-dependent.\n"
        "  • The Swing Setup Score RANKS setup quality; it does NOT establish "
        "market-beating returns.\n"
        "  → Single-name entry timing is LOW confidence. Use quality/valuation/"
        "catalysts/risk for allocation, technicals for setup + risk definition.\n"
        f"\n{SAFETY}"
    )


if __name__ == "__main__":
    mcp.run()
