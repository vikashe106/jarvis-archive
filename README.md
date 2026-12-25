> **Archived, December 2026.** This is a read-only archive of JARVIS, a personal research
> project. It is not maintained and nothing here is investment advice.
>
> This is a cleaned copy. Account numbers, balances, positions, machine names, personal paths,
> session diaries and logs were removed or replaced with placeholders (accounts `••••0001`,
> `••••0002`; user `you`; round dollar amounts). Market data is not included, because it is
> licensed or too large; the `scripts/` folder shows how it was fetched. `.env.example` is also
> omitted: `jarvis/config.py` lists every setting.
>
> `main` is the final integrated version. The `archive/*` branches hold work that was never merged.
> Start with [docs/WHAT_WE_FOUND.md](docs/WHAT_WE_FOUND.md) for the results and
> [docs/SYSTEM_MAP.md](docs/SYSTEM_MAP.md) for the design. Some documents still refer to files
> that exist only in the private original (for example `PROJECT_STATE.md`).

# JARVIS

A personal quantitative research, market-intelligence, portfolio- and
risk-management, and (eventually) autonomous trading platform, operated like a
very small quantitative fund.

**Status (re-checked 2026-12-14 with `jarvis status`): research-first. The three
live authorizations ARE set in `.env` (autonomous trading enabled, live mode, a
$2,000 capital limit, account ••••0002), but no
strategy in `strategy_registry.yaml` is `APPROVED_LIVE`, so no strategy may send a
real order, and a drawdown circuit breaker is active. An execution engine exists
(`jarvis/execution/engine.py`), gated by every pipeline stage. Current state: `PROJECT_STATE.md`;
every part and its status: `jarvis_map.yaml`; how it fits together: `docs/SYSTEM_MAP.md`.**

---

## What it optimises for

Repeatable positive **net** expectancy and risk-adjusted alpha after spreads,
slippage, transaction costs, execution uncertainty, taxes, and realistic market
constraints.

Not trade count. Not activity. Every candidate trade competes against holding
cash, keeping an existing position, and buying the benchmark. Finding zero
opportunities is a valid outcome.

---

## Quick start

```powershell
cd C:\Users\you\jarvis

.\jarvis.cmd status              # autonomy and risk state
.\jarvis.cmd health              # provider connectivity
.\jarvis.cmd universe stats
.\jarvis.cmd broker status

.\.venv\Scripts\python.exe -m pytest -q   # test suite
```

> **Windows note.** Do not use `.\.venv\Scripts\Activate.ps1`. Windows ships
> with the PowerShell execution policy set to Restricted, so activation is
> refused -- and it fails in a way that leaves `python` resolving to the Windows
> Store stub, which has none of the dependencies installed. The error you get is
> a confusing `ModuleNotFoundError: No module named 'pydantic'` rather than
> anything about policy.
>
> Use `.\jarvis.cmd` (a batch file, not subject to the policy) or call the
> interpreter directly with `.\.venv\Scripts\python.exe -m jarvis.cli.main`.
> Both are exactly equivalent to activating first.


To supply API credentials, see **`RUNBOOK.md` §1**. They go in a local `.env`
file — never in a commit, a chat, or a screenshot.

---

## Safety posture

| Control | State |
|---|---|
| `AUTONOMOUS_TRADING_ENABLED` | `false` (default, operator-only to change) |
| `LIVE_CAPITAL_LIMIT_USD` | unset → **zero**, never unlimited |
| Live trading requires | master flag **and** capital limit **and** nominated account |
| RiskManager | implemented, unconditional veto, no override parameter |
| Kill switches | env var, CLI, and automatic circuit breakers |
| Order placement | only via the Execution Engine, after every pipeline gate |
| LLM authority | classification and research only; never an order |

An LLM may never produce an executable order. Orders come from deterministic
Python strategy logic through deterministic risk controls.

---

## Documentation

| File | Purpose |
|---|---|
| `CLAUDE.md` | The durable contract — read first every session |
| `docs/SYSTEM_MAP.md` | The one-page picture of both stacks; wins over this README when they disagree |
| `ARCHITECTURE.md` | Layers, data flow, module responsibilities |
| `RUNBOOK.md` | Operator procedures: credentials, kill switch, incidents |
| `PROJECT_STATE.md` | Where the build actually is |
| `DECISIONS.md` | Architecture decision record |
| `DATA_CATALOG.md` | What each provider verifiably gives us |
| `docs/ROBINHOOD_CAPABILITIES.md` | Verified broker capabilities and constraints |
| `docs/FUTURE_DATA_GAPS.md` | Evidence required before buying any data |
| `strategy_registry.yaml` | Strategy lifecycle states |
| `config/risk_policy.yaml` | Hard risk limits — operator-only |
| `research_ledger.jsonl` | Append-only experiment record, including rejections |

---

## Build phases

The phase list that stood here (written 2026-09-01) was out of date by months and has been
removed rather than left to mislead. For what exists and what state each part is in, see
`jarvis_map.yaml` (27 wings) and `PROJECT_STATE.md`.

---

## Cost

EODHD is the one paid data provider (operator decision, 2026-12-10). Tiingo's paid Power
plan was cancelled; its free tier is still used as extra data. Every other provider is free
at the tier in use. See `CLAUDE.md`, "Data stack".
