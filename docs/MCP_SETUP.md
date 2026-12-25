# One MCP server for both machines

`jarvis/mcp_server.py` is the only JARVIS MCP server. It serves **34 read-only
tools**: the 18 from the `jarvis/` package plus the 16 from the Mac stack
(`mac/jarvis_mcp_server.py`). Every tool is annotated read-only, none can reach an
order or broker-write path, and `tests/safety/test_mcp_server_readonly.py` enforces
that for both halves.

The server runs as a local process on each computer. A shared Claude account does
not share it. What is shared is the code, through this repository.

## The tools

| From | Tools |
|---|---|
| `jarvis/` | `xray`, `holdings`, `fundamentals`, `value`, `benford`, `evaluate_stock`, `screen`, `optimize`, `pipeline_latest`, `pipeline_run`, `pipeline_status`, `context`, `context_learn`, `recent_catalysts`, `note_new`, `note_check`, `refdata_status`, `status` |
| `mac/` | `market_regime`, `scan_market`, `scan_universe`, `swing_proposal`, `evaluate_stock_swing`, `valuation`, `dcf_valuation_risk`, `realtime_price`, `revision_momentum`, `insider_activity`, `core_satellite_status`, `portfolio_review`, `position_exit_check`, `stress_test_portfolio`, `check_hypothesis`, `honest_ledger` |

Two Mac tools were renamed: `evaluate_stock` is `evaluate_stock_swing` (the name was
taken) and `trade_proposal` is `swing_proposal` (a "trade_" name reads as an order
action). Nothing else changed.

## Windows desktop

Nothing to do. `.mcp.json` already points at this repo and its `.venv`. Restart
Claude Code in the repo folder and approve the `jarvis` server if asked.

## Mac

You need the full repository, not only the flat tool files, because the server
imports the `jarvis/` package as well.

```bash
git clone https://github.com/OWNER/jarvis.git ~/jarvis-repo
cd ~/jarvis-repo
git checkout merged-mcp-server        # until it is merged to main
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-research.txt
```

Keys: create `~/jarvis-repo/.env` from `.env.example` and fill in your own keys. It is
never committed and never synced. The Mac tools also read your existing
`~/.jarvis.env`.

Register the server for Claude Code on the Mac:

```bash
claude mcp add jarvis --scope user -- ~/jarvis-repo/.venv/bin/python ~/jarvis-repo/jarvis/mcp_server.py
```

For Claude Desktop, replace the old `jarvis` entry in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "jarvis": {
      "command": "/Users/you/jarvis-repo/.venv/bin/python",
      "args": ["/Users/you/jarvis-repo/jarvis/mcp_server.py"]
    }
  }
}
```

Remove the old entry that points at `~/jarvis_mcp_server.py`, otherwise two servers
named `jarvis` collide.

Alternative for Claude Code opened inside the clone: `.mcp.json` reads
`JARVIS_PYTHON` and `JARVIS_REPO` and falls back to this desktop's paths, so set
those two variables and it works unchanged.

If you only control this desktop remotely from the Mac, the Mac needs none of this:
the desktop's server is the one in use.

## Check it

In a new session, `/mcp` should list `jarvis` with 34 tools. `status` and
`honest_ledger` are safe first calls.

## Known limits

- Mac state files (`~/.weekly_state.json`, `~/research_ledger.jsonl`) are found next to
  the Mac module, then in the home directory, then at the repo root. The Mac's
  home ledger and the repo's `research_ledger.jsonl` are different files. Which is
  canonical is an open question in `docs/SYSTEM_MAP.md`.
- `mac/jarvis_mcp_server.py` still runs alone if launched directly, for the Mac's
  existing setup, until you switch it over.
- Exposing both risk toolsets together does not wire the Mac's `open_risk`,
  `stress_test` and `circuit_breaker` into the order pipeline's `RiskManager`. That
  is a separate change and must only add checks, never loosen one.
- `realtime_price` still mentions a Webull feed, which the Mac README says is retired.
