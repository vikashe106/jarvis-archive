"""Record the paper account's state and redraw the local dashboard. Read-only.

    .\\.venv\\Scripts\\python.exe scripts\\paper_snapshot.py

Every run appends one line to data/paper/history.jsonl -- account value, cash,
positions marked at live Webull prices, and SPY for comparison -- then rewrites
data/paper/dashboard.html, a self-contained page that reloads itself every
minute. Open it in a browser and leave it open.

Nothing here can place or cancel an order. It builds the paper broker only to
READ it, so the same fail-closed account check applies: if the keys stop
pointing at exactly one verified paper account, the snapshot refuses too.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HISTORY = "history.jsonl"
PAGE = "dashboard.html"
LOGS = "logs"


def _runner():
    """The trade runner's quote helper, loaded from its file (scripts/ is not
    a package)."""
    spec = importlib.util.spec_from_file_location("run_paper_apex", REPO / "scripts/run_paper_apex.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _f(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


# Every paper sleeve: name -> (state folder under data/paper, sandbox account class).
# APEX keeps the original folder and the configured account; a comparison sleeve
# has its own of both so the two books never mix.
SLEEVES = {"apex": ("", None), "ai": ("sleeves/ai", "INDIVIDUAL_MARGIN")}


def sleeve_root(data_root: Path, sleeve: str) -> Path:
    sub = SLEEVES[sleeve][0]
    return data_root / "paper" / sub if sub else data_root / "paper"


def take_snapshot(args, sleeve: str = "apex") -> dict:
    from jarvis.config import Settings
    from jarvis.providers.broker.webull_paper import WebullPaperBroker

    runner = _runner()
    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=False)
    settings = Settings()
    if SLEEVES[sleeve][1]:
        settings = settings.model_copy(update={"webull_paper_account_class": SLEEVES[sleeve][1]})
    broker = WebullPaperBroker.from_settings(settings)  # verifies, fails closed
    portfolio = broker.portfolio()
    symbols = sorted({p.symbol for p in portfolio.positions} | {"SPY"})
    quotes = runner.webull_quotes(symbols, settings, args.market_token_dir)

    state = runner._load_state(sleeve_root(args.data_root, sleeve))
    stops = state.get("stops", {})
    positions = []
    for p in portfolio.positions:
        q = quotes.get(p.symbol)
        price = _f(q.effective_price) if q else _f(p.last_price)
        cost = _f(p.average_buy_price)
        qty = float(p.quantity)
        positions.append({
            "symbol": p.symbol,
            "qty": qty,
            "cost": cost,
            "price": price,
            "value": qty * price if price is not None else None,
            "pnl": qty * (price - cost) if price is not None and cost is not None else None,
            "pnl_pct": (price / cost - 1) if price and cost else None,
            "stop": _f((stops.get(p.symbol) or {}).get("stop")),
        })
    try:
        open_orders = [
            {k: leg.get(k) for k in ("symbol", "side", "total_quantity", "filled_quantity",
                                     "limit_price", "status", "place_time_at")}
            for leg in broker.open_order_legs()
        ]
    except Exception as exc:  # pragma: no cover - network dependent
        open_orders = [{"error": type(exc).__name__}]

    spy = quotes.get("SPY")
    from jarvis.apex.feasibility import real_nav, scale

    nav = real_nav()
    feas = scale(positions, float(portfolio.total_value), nav) if nav is not None else None
    return {
        "feasibility": {k: feas[k] for k in ("nav", "feasible", "total", "infeasible", "weight_kept")}
        if feas else None,
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "value": float(portfolio.total_value),
        "cash": float(portfolio.cash),
        "invested": sum(p["value"] or 0.0 for p in positions),
        "spy": _f(spy.effective_price) if spy else None,
        "positions": positions,
        "open_orders": open_orders,
        "last_rebalance": state.get("last_rebalance"),
        "account": f"Webull sandbox {broker.account_class}" if broker.sandbox else "Webull paper",
    }


def load_history(root: Path) -> list[dict]:
    path = root / HISTORY
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def build_scorecard(root: Path, history: list[dict]):
    """Score closed paper trades from the append-only ledger, with SPY over
    each trade's own window taken from the snapshot history."""
    if root.name in {"alert", "control"}:
        # The timing runner's trade log records submissions, including unfilled limits.
        return None, []
    from jarvis.apex.scorecard import pair_trades, score

    path = root / "trades.jsonl"
    events = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    spy_points = [(dt.datetime.fromisoformat(h["ts"]), h["spy"]) for h in history if h.get("spy")]

    def spy_at(ts: dt.datetime):
        before = [v for t, v in spy_points if t <= ts]
        if before:
            return before[-1]
        return spy_points[0][1] if spy_points else None

    closed, _ = pair_trades(events, spy_at=spy_at)
    return score(closed), closed


def latest_log(root: Path, lines: int = 60) -> str:
    logs = sorted((root / LOGS).glob("trade-*.txt")) if (root / LOGS).exists() else []
    if not logs:
        return "no trade run yet"
    text = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()
    keep = [t for t in text if " INFO " not in t and " WARNING " not in t and "token" not in t.lower()]
    return f"{logs[-1].name}\n" + "\n".join(keep[-lines:])


def render(history: list[dict], log: str, card=None, closed=None) -> str:
    """One self-contained page: data embedded, no network, reloads each minute."""
    now = history[-1] if history else {}
    data = json.dumps(
        [{"ts": h["ts"], "value": h["value"], "spy": h.get("spy")} for h in history[-5000:]]
    )
    start = history[0]["value"] if history else None
    total_ret = (now["value"] / start - 1) if history and start else None
    spy0 = next((h["spy"] for h in history if h.get("spy")), None)
    spy_ret = (now["spy"] / spy0 - 1) if now.get("spy") and spy0 else None

    def money(x):
        return "—" if x is None else f"${x:,.2f}"

    def pct(x):
        return "—" if x is None else f"{x:+.2%}"

    def cls(x):
        return "" if not x else ("pos" if x > 0 else "neg")

    def rnow(p):
        if p.get("price") is None or not p.get("cost") or not p.get("stop") or p["cost"] <= p["stop"]:
            return None
        return (p["price"] - p["cost"]) / (p["cost"] - p["stop"])

    # Scorecard block: the question the whole book exists to answer.
    if card is None:
        score_html = "<div class='panel muted'>No scorecard yet</div>"
    else:
        def ci(c, f):
            return "" if c is None else f"<div class='k'>95% CI {f(c[0])} to {f(c[1])}</div>"
        rfmt = lambda v: f"{v:+.2f}R"  # noqa: E731
        tone = ("neg" if card.verdict.startswith("NEGATIVE") else
                "pos" if card.verdict.startswith("POSITIVE") else "muted")
        closed_rows = "".join(
            f"<tr><td>{html.escape(t.symbol)}</td><td>{t.opened:%Y-%m-%d}</td><td>{t.closed:%Y-%m-%d}</td>"
            f"<td>{html.escape(t.barrier)}</td><td>{money(t.entry)}</td><td>{money(t.exit)}</td>"
            f"<td class='{cls(t.r_multiple)}'>{'—' if t.r_multiple is None else f'{t.r_multiple:+.2f}R'}</td>"
            f"<td class='{cls(t.excess_vs_spy)}'>{pct(t.excess_vs_spy)}</td></tr>"
            for t in sorted(closed or [], key=lambda t: t.closed, reverse=True)
        ) or "<tr><td colspan='8' class='muted'>No closed trades yet</td></tr>"
        score_html = f"""<div class="verdict {tone}">{html.escape(card.verdict)}</div>
<div class="tiles">
  <div class="tile"><div class="k">Closed trades</div><div class="v">{card.n}</div><div class="k">stop {card.barriers.get('stop', 0)} · target {card.barriers.get('target', 0)} · time {card.barriers.get('time', 0)} · rotated {card.barriers.get('rotated', 0)}</div></div>
  <div class="tile"><div class="k">Win rate</div><div class="v">{pct(card.win_rate)}</div>{ci(card.win_rate_ci, lambda v: f"{v:.0%}")}</div>
  <div class="tile"><div class="k">Mean R per trade</div><div class="v {cls(card.mean_r)}">{'—' if card.mean_r is None else rfmt(card.mean_r)}</div>{ci(card.mean_r_ci, rfmt) or "<div class='k'>interval after 8 trades</div>"}</div>
  <div class="tile"><div class="k">Mean excess vs SPY</div><div class="v {cls(card.mean_excess)}">{pct(card.mean_excess)}</div><div class="k">beat SPY {card.beat_spy} of {card.n}</div></div>
</div>
<div class="panel" style="margin-top:10px"><table><thead><tr><th>Symbol</th><th>Opened</th><th>Closed</th><th>Barrier</th><th>Entry</th><th>Exit</th><th>R</th><th>vs SPY</th></tr></thead><tbody>{closed_rows}</tbody></table></div>"""

    rows = "".join(
        f"<tr><td>{html.escape(p['symbol'])}</td><td>{p['qty']:,.0f}</td>"
        f"<td>{money(p['cost'])}</td><td>{money(p['price'])}</td><td>{money(p['value'])}</td>"
        f"<td class='{cls(p['pnl'])}'>{money(p['pnl'])}</td>"
        f"<td class='{cls(p['pnl_pct'])}'>{pct(p['pnl_pct'])}</td>"
        f"<td class='{cls(rnow(p))}'>{'—' if rnow(p) is None else f'{rnow(p):+.2f}R'}</td>"
        f"<td>{money(p['stop'])}</td></tr>"
        for p in sorted(now.get("positions", []), key=lambda p: -(p["value"] or 0))
    ) or "<tr><td colspan='9' class='muted'>No positions yet</td></tr>"
    orders = (
        "<tr><th>Symbol</th><th>Side</th><th>Qty</th><th>Filled</th><th>Limit</th>"
        "<th>Status</th><th>Placed (UTC)</th></tr>"
        + "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(v if v is not None else '—'))}</td>"
                             for v in o.values()) + "</tr>"
            for o in now.get("open_orders", [])
        )
        if now.get("open_orders") else "<tr><td class='muted'>No open orders</td></tr>"
    )
    updated = now.get("ts", "never")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="60">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>JARVIS Paper Book</title>
<style>
:root {{ --bg:#f7f7f5; --panel:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e3e2dd;
  --accent:#2f6fde; --bench:#9a9a93; --pos:#1a7f4b; --neg:#c23b30; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141413; --panel:#1e1e1c; --ink:#ecebe6;
  --muted:#9b9a93; --line:#33332f; --accent:#6d9cf0; --bench:#77766f; --pos:#4cc38a; --neg:#f07167; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif }}
main {{ max-width:1080px; margin:0 auto; padding:20px 16px 40px }}
h1 {{ font-size:18px; margin:0 }} h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:28px 0 8px }}
.sub {{ color:var(--muted); font-size:12px; margin-top:4px }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-top:16px }}
.tile {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px }}
.tile .k {{ color:var(--muted); font-size:12px }} .tile .v {{ font-size:22px; font-weight:600; margin-top:2px; font-variant-numeric:tabular-nums }}
.panel {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; overflow-x:auto }}
table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums }}
th,td {{ text-align:right; padding:7px 8px; border-bottom:1px solid var(--line); white-space:nowrap }}
th:first-child,td:first-child {{ text-align:left }} th {{ color:var(--muted); font-weight:500; font-size:12px }}
.pos {{ color:var(--pos) }} .neg {{ color:var(--neg) }} .muted {{ color:var(--muted) }}
pre {{ margin:0; font:12px/1.4 ui-monospace,Consolas,monospace; white-space:pre-wrap; color:var(--muted) }}
.legend {{ display:flex; gap:16px; font-size:12px; color:var(--muted); margin:0 0 6px 4px }}
.sw {{ display:inline-block; width:10px; height:3px; border-radius:2px; vertical-align:middle; margin-right:5px }}
.verdict {{ background:var(--panel); border:1px solid var(--line); border-left:4px solid currentColor; border-radius:8px; padding:10px 12px; font-weight:500 }}
.note {{ font-size:12px; color:var(--muted); margin-top:18px }}
</style></head><body><main>
<h1>JARVIS paper book — APEX top-N</h1>
<div class="sub">{html.escape(now.get("account", ""))} · updated {html.escape(updated)} UTC · reloads every minute · last rebalance {html.escape(str(now.get("last_rebalance") or "none"))}</div>
<div class="tiles">
  <div class="tile"><div class="k">Account value</div><div class="v">{money(now.get("value"))}</div></div>
  <div class="tile"><div class="k">Return since start</div><div class="v {cls(total_ret)}">{pct(total_ret)}</div></div>
  <div class="tile"><div class="k">SPY, same period</div><div class="v {cls(spy_ret)}">{pct(spy_ret)}</div></div>
  <div class="tile"><div class="k">Invested</div><div class="v">{money(now.get("invested"))}</div></div>
  <div class="tile"><div class="k">Cash</div><div class="v">{money(now.get("cash"))}</div></div>
</div>
<h2>Value vs SPY (both rebased to 100)</h2>
<div class="panel"><div class="legend"><span><span class="sw" style="background:var(--accent)"></span>Paper book</span><span><span class="sw" style="background:var(--bench)"></span>SPY</span></div>
<svg id="chart" width="100%" height="240" role="img" aria-label="Paper book value versus SPY"></svg></div>
<h2>Scorecard — is APEX actually working?</h2>
{score_html}
<h2>Positions</h2>
<div class="panel"><table><thead><tr><th>Symbol</th><th>Shares</th><th>Avg cost</th><th>Price</th><th>Value</th><th>P&amp;L</th><th>P&amp;L %</th><th>R now</th><th>Stop</th></tr></thead><tbody>{rows}</tbody></table></div>
<h2>Open orders</h2>
<div class="panel"><table><tbody>{orders}</tbody></table></div>
<h2>Latest trade run</h2>
<div class="panel"><pre>{html.escape(log)}</pre></div>
<div class="note">Simulated money in Webull's sandbox. Entries carry an ASSUMED edge, not a measured one: this is a shadow record of the APEX ranking, not evidence of profitability until it beats SPY over a meaningful sample.</div>
</main>
<script>
const data = {data};
const svg = document.getElementById('chart');
function draw() {{
  const W = svg.clientWidth || 800, H = 240, P = 36;
  svg.innerHTML = '';
  if (data.length < 2) {{ svg.innerHTML = `<text x="12" y="24" fill="currentColor" opacity=".6">Chart appears after two snapshots</text>`; return; }}
  const v0 = data[0].value, s0 = (data.find(d => d.spy) || {{}}).spy;
  const a = data.map(d => 100 * d.value / v0), b = data.map(d => s0 && d.spy ? 100 * d.spy / s0 : null);
  const all = a.concat(b.filter(x => x !== null)); let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 0.5) {{ lo -= 0.25; hi += 0.25; }}
  const x = i => P + (W - P - 8) * i / (data.length - 1), y = v => 8 + (H - 30) * (hi - v) / (hi - lo);
  const css = getComputedStyle(document.documentElement);
  const path = (arr, color) => {{ let d = ''; arr.forEach((v, i) => {{ if (v === null) return; d += (d ? 'L' : 'M') + x(i).toFixed(1) + ',' + y(v).toFixed(1); }});
    return `<path d="${{d}}" fill="none" stroke="${{color}}" stroke-width="2" stroke-linejoin="round"/>`; }};
  let g = '';
  for (let k = 0; k <= 4; k++) {{ const v = lo + (hi - lo) * k / 4;
    g += `<line x1="${{P}}" x2="${{W - 8}}" y1="${{y(v)}}" y2="${{y(v)}}" stroke="${{css.getPropertyValue('--line')}}"/>`;
    g += `<text x="${{P - 6}}" y="${{y(v) + 4}}" text-anchor="end" font-size="11" fill="${{css.getPropertyValue('--muted')}}">${{v.toFixed(1)}}</text>`; }}
  svg.innerHTML = g + path(b, css.getPropertyValue('--bench')) + path(a, css.getPropertyValue('--accent'));
}}
draw(); addEventListener('resize', draw);
</script></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--market-token-dir", type=Path, default=REPO / "conf")
    args = parser.parse_args()
    # Every data path in the package resolves through JARVIS_DATA_ROOT (jarvis/paths.py);
    # set it before any jarvis module is imported.
    os.environ.setdefault("JARVIS_DATA_ROOT", str(args.data_root))

    from jarvis.heartbeat import beat

    failures = []
    for sleeve in SLEEVES:
        root = sleeve_root(args.data_root, sleeve)
        if sleeve != "apex" and not root.exists():
            continue  # a sleeve starts recording once its runner has run once
        root.mkdir(parents=True, exist_ok=True)
        try:
            snap = take_snapshot(args, sleeve)
        except Exception as exc:  # one sleeve failing must not stop the other
            print(f"{sleeve}: snapshot failed: {type(exc).__name__}: {exc}")
            failures.append(f"{sleeve}: {type(exc).__name__}")
            continue
        with (root / HISTORY).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap, default=str) + "\n")
        history = load_history(root)
        card, closed = build_scorecard(root, history)
        if sleeve == "apex":
            (root / PAGE).write_text(render(history, latest_log(root), card, closed), encoding="utf-8")
        print(f"{sleeve} snapshot {snap['ts']}: value ${snap['value']:,.2f}, "
              f"{len(snap['positions'])} positions")
    try:  # the prospective SMA200 record (jarvis/apex/sma200.py): one row per trading day
        from jarvis.apex import sma200

        sma200.record()
    except Exception as exc:
        failures.append(f"sma200: {type(exc).__name__}")
    beat("paper_snapshot", ok=not failures, note="; ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
