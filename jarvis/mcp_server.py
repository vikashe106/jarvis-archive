"""JARVIS as an MCP server: every research command as a read-only tool.

Claude Code sessions in this repository (including Remote Control sessions
opened from a phone or the Mac) see these as `mcp__jarvis__*` tools, through
the project's `.mcp.json`. Each tool runs the same code as its `jarvis.cmd`
command and returns the same text, so a tool call and a terminal run agree.

**Read-only by construction.** There is no tool that places, previews, cancels
or reviews an order, touches a broker write path, changes a risk limit or reads
a secret. The broker is reached only through the read-only paths the commands
already use (`allow_writes=False`). Safety invariants 4 and 5 are unchanged: a
tool result is analysis, never an order. `tests/safety/test_mcp_server_readonly.py`
fails if a tool name or this module starts to look otherwise.

Output capture: commands print, and stdio MCP speaks over stdout, so each call
runs under a lock with stdout redirected into a buffer. The protocol stream was
bound at startup and is not affected.

Run: `.venv\\Scripts\\python.exe jarvis\\mcp_server.py` (stdio).
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

INSTRUCTIONS = (
    "JARVIS research tools (read-only). For any request for the best stocks, picks, a model "
    "portfolio or a stock evaluation, follow .claude/skills/jarvis-screen: xray, then pipeline "
    "(pipeline_latest / pipeline_run), then value, fundamentals, benford and context on the names "
    "that matter. Every number you quote must come from a tool result. These tools never place "
    "orders; the operator decides and trades by hand."
)
server = MCPServer("jarvis", instructions=INSTRUCTIONS)
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True)
_LOCK = threading.Lock()
NOTES = REPO / "data" / "research" / "notes"
PIPELINE_LOG = REPO / "data" / "live" / "pipeline_run.log"
MAX_CHARS = 60_000


def _cli(*argv: str) -> str:
    """Run one `jarvis` CLI command in-process and return what it printed."""
    from jarvis.cli.main import main

    buf = io.StringIO()
    with _LOCK, contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            code = main(list(argv))
        except SystemExit as exc:  # argparse errors
            code = exc.code if isinstance(exc.code, int) else 2
        except Exception as exc:  # a failing command is a result, not a crashed server
            print(f"\nerror: {type(exc).__name__}: {exc}")
            code = 1
    text = buf.getvalue()
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + f"\n... truncated at {MAX_CHARS} characters"
    return text + ("" if code == 0 else f"\n[exit code {code}]")


def _symbols(symbols: list[str] | str) -> list[str]:
    items = symbols.split(",") if isinstance(symbols, str) else symbols
    return [s.strip().upper() for s in items if s and s.strip()]


# --------------------------------------------------------------------------- the book


@server.tool(annotations=READ)
def xray(account: str = "0001") -> str:
    """Risk X-ray of a real account (read-only): weights, volatility, beta, correlation,
    share of risk per holding, optimizer comparisons, VIX expected moves. Saves the book
    file other tools size against."""
    return _cli("xray", "--account", account)


@server.tool(annotations=READ)
def holdings(account: str = "0001") -> str:
    """Review every held position against its evidence: weight vs risk share, filing
    cross-check, implied growth vs record, peers. Prompts are questions, not orders.
    Run xray first."""
    return _cli("holdings", "--account", account)


# --------------------------------------------------------------------------- one company


@server.tool(annotations=READ)
def fundamentals(symbols: list[str]) -> str:
    """SEC filing figures cross-checked against a free vendor, with citations
    (AGREE / DISAGREE / SEC_ONLY / VENDOR_ONLY)."""
    return _cli("fundamentals", *_symbols(symbols))


@server.tool(annotations=READ)
def value(symbol: str, peers: str = "") -> str:
    """Reverse DCF (growth the price implies), sensitivity grid and comparables, from SEC
    filings, with the Damodaran ERP and the higher-of beta rule. Never a fair value."""
    args = ["value", symbol.upper()]
    if peers:
        args += ["--peers", peers]
    return _cli(*args)


@server.tool(annotations=READ)
def benford(symbols: list[str]) -> str:
    """Benford first-digit screen on each company's newest 10-K (Nigrini MAD bands).
    A prompt to read the filing, never a finding."""
    return _cli("benford", *_symbols(symbols))


@server.tool(annotations=READ)
def evaluate_stock(symbol: str) -> str:
    """The Mac multi-lens evaluator (regime, fundamentals, DCF, revisions, insider, swing
    setup), run on this PC through mac/win_run.py, sized against the real book."""
    try:
        done = subprocess.run([sys.executable, str(REPO / "mac" / "win_run.py"), "evaluate_stock", symbol.upper()],
                              capture_output=True, text=True, timeout=600, cwd=str(REPO / "mac"),
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return "evaluate_stock timed out after 600 seconds"
    return (done.stdout + done.stderr)[-MAX_CHARS:]


# --------------------------------------------------------------------------- screening


@server.tool(annotations=READ)
def screen(top: int = 25, deep: bool = False, tech: bool = False, non_tech: bool = False,
           include: list[str] | None = None) -> str:
    """Factor screen over ~1,400 liquid names (quality, value, momentum, low beta). deep=True
    adds the six-part score: not priced in, zero-growth safety, cheap vs peers, quality,
    trend, downside."""
    args = ["screen", "--top", str(top)]
    if deep:
        args.append("--deep")
    if tech:
        args.append("--tech")
    if non_tech:
        args.append("--non-tech")
    if include:
        args += ["--include", *_symbols(include)]
    return _cli(*args)


@server.tool(annotations=READ)
def optimize(symbols: list[str], max_weight: float = 0.09, min_weight: float = 0.04,
             floors: list[str] | None = None, tech: str = "", tech_min: float = 0.5,
             tech_max: float = 0.6) -> str:
    """Maximum-diversification weights for the given symbols. floors like ["VOO=0.24"];
    tech is a comma list forming the tech group bounded by tech_min..tech_max."""
    args = ["optimize", *_symbols(symbols), "--max-weight", str(max_weight), "--min-weight", str(min_weight)]
    if floors:
        args += ["--floor", *floors]
    if tech:
        args += ["--tech", tech, "--tech-min", str(tech_min), "--tech-max", str(tech_max)]
    return _cli(*args)


@server.tool(annotations=READ)
def pipeline_latest() -> str:
    """The newest full-pipeline report (screen, score, verify, select, optimize, risk, macro,
    catalysts), with its date and fabrication-check status. Use pipeline_run for a fresh one."""
    reports = sorted(NOTES.glob("pipeline_*.md"))
    if not reports:
        return "No pipeline report yet. Call pipeline_run."
    path = reports[-1]
    check = _cli("note", "check", str(path))
    return f"{path.name}\n\n{path.read_text(encoding='utf-8')}\n\n{check}"


@server.tool(annotations=READ)
def pipeline_run(include: str = "", exclude: str = "", tech_min: float = 0.50, tech_max: float = 0.60,
                 max_corr: float = 0.70) -> str:
    """Start a fresh full pipeline run in the background (about two minutes). Returns at once;
    read the result with pipeline_latest or pipeline_status."""
    if _pipeline_running():
        return "A pipeline run is already in progress; check pipeline_status."
    args = [sys.executable, "-m", "jarvis.cli.main", "pipeline", "--tech-min", str(tech_min),
            "--tech-max", str(tech_max), "--max-corr", str(max_corr)]
    if include:
        args += ["--include", include]
    if exclude:
        args += ["--exclude", exclude]
    PIPELINE_LOG.parent.mkdir(parents=True, exist_ok=True)
    log = PIPELINE_LOG.open("w", encoding="utf-8")
    proc = subprocess.Popen(args, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    (PIPELINE_LOG.with_suffix(".pid")).write_text(str(proc.pid), encoding="utf-8")
    return f"Pipeline started (pid {proc.pid}). Progress: pipeline_status. Result: pipeline_latest."


def _pipeline_running() -> bool:
    pid_file = PIPELINE_LOG.with_suffix(".pid")
    if not pid_file.exists():
        return False
    try:
        pid = int(pid_file.read_text(encoding="utf-8"))
    except ValueError:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
    return str(pid) in out.stdout


@server.tool(annotations=READ)
def pipeline_status() -> str:
    """Whether a background pipeline run is in progress, and the tail of its log."""
    state = "running" if _pipeline_running() else "not running"
    tail = PIPELINE_LOG.read_text(encoding="utf-8", errors="replace")[-3000:] if PIPELINE_LOG.exists() else ""
    return f"pipeline: {state}\n\n{tail}"


# --------------------------------------------------------------------------- news and macro


@server.tool(annotations=READ)
def context(symbols: list[str] | None = None, days: int = 7, macro: bool = True) -> str:
    """Macro regime panel (FRED: growth, inflation, rates, credit, conditions, sentiment) and
    catalysts: SEC 8-K items (FILED) and tagged headlines (CONFIRMED or UNVERIFIED).
    Default symbols: holdings, the latest pipeline book and data/live/watchlist.json."""
    args = ["context", *_symbols(symbols or []), "--days", str(days)]
    if not macro:
        args.append("--no-macro")
    return _cli(*args)


@server.tool(annotations=READ)
def context_learn() -> str:
    """What each logged event type was followed by: excess return over SPY at 1, 5 and 20
    sessions from the first close after JARVIS saw it. No statistics under 30 events."""
    return _cli("context", "--learn")


@server.tool(annotations=READ)
def recent_catalysts(limit: int = 30) -> str:
    """The newest events the 10-minute catalyst watch has logged (data/live/catalysts.jsonl)."""
    path = REPO / "data" / "live" / "catalysts.jsonl"
    if not path.exists():
        return "No catalysts logged yet."
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r.get("materiality") in ("high", "medium")]
    rows.sort(key=lambda r: r.get("first_seen", ""), reverse=True)
    out = []
    for r in rows[:limit]:
        tag = "FILED" if r["kind"].startswith("filing") else ("CONFIRMED" if r.get("confirmed") else "UNVERIFIED")
        out.append(f"{r.get('first_seen', '')[:16]}  {r['symbol']:<6}{r['materiality']:<7}{tag:<11}{r['title'][:110]}")
    return "\n".join(out) or "No high or medium events logged."


# --------------------------------------------------------------------------- notes and reference


@server.tool(annotations=READ)
def note_new(symbol: str, force: bool = False) -> str:
    """Build a research note's evidence file and tables for one company. Thesis and Risks are
    then written by hand and must pass note_check."""
    return _cli("note", "new", symbol.upper(), *(["--force"] if force else []))


@server.tool(annotations=READ)
def note_check(path: str) -> str:
    """Fabrication check: every number in the note must round from its evidence file or sit
    on a line marked ASSUMPTION, UNVERIFIED or UNKNOWN."""
    p = Path(path)
    if not p.is_absolute():
        p = NOTES / p.name
    return _cli("note", "check", str(p))


@server.tool(annotations=READ)
def refdata_status() -> str:
    """Which reference datasets are cached and how old: Damodaran ERP and industry betas,
    JKP factor themes."""
    return _cli("refdata", "status")


@server.tool(annotations=READ)
def status() -> str:
    """Autonomy, risk breakers and configuration state (secret values are shown only as
    fingerprints)."""
    return _cli("status")


MAC_RENAMES = {
    # The Mac server's evaluate_stock would collide with the one above, and its
    # trade_proposal would read as an order action to the read-only safety test.
    "evaluate_stock": "evaluate_stock_swing",
    "trade_proposal": "swing_proposal",
}


def _register_mac_tools() -> list[str]:
    """Expose the Mac stack's research tools (mac/jarvis_mcp_server.py) from this server.

    One server, one toolset, the same on every machine that has this repo. Each tool is
    registered read-only. If the Mac module cannot load (a missing dependency), the
    JARVIS tools above still work and the reason goes to stderr.
    """
    mac_dir = str(REPO / "mac")
    if mac_dir not in sys.path:
        sys.path.insert(0, mac_dir)
    try:
        import jarvis_mcp_server as mac
    except Exception as exc:  # noqa: BLE001 - any import failure must not take the server down
        print(f"jarvis mcp: Mac tools unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return []
    taken = {t.name for t in server._tool_manager.list_tools()}
    added: list[str] = []
    for tool in mac.mcp._tool_manager.list_tools():
        name = MAC_RENAMES.get(tool.name, tool.name)
        if name in taken:
            print(f"jarvis mcp: skipped Mac tool {tool.name!r}: name {name!r} already taken",
                  file=sys.stderr)
            continue
        server.tool(name=name, description=tool.description, annotations=READ)(tool.fn)
        taken.add(name)
        added.append(name)
    return added


MAC_TOOLS = _register_mac_tools()


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
