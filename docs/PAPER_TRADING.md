# Paper trading: APEX top-N on Webull

> **RETIRED (operator, 2026-12-10).** Webull is retired; the Mac README dates it
> 2026-11-29. This document describes the Webull sandbox paper book as it ran and is
> kept as history. Do not re-authorize Webull or build on this. Its scheduled jobs
> are all Disabled (checked 2026-12-13): see `docs/SYSTEM_MAP.md`, section 7. The current paper
> experiment is Alpaca: `docs/PAPER_TIMING_EXPERIMENT.md`.

Branch `webull-paper-trading`, started 2026-09-23. Operator's choices: their own
Webull paper account, the APEX top-N shortlist, fully automatic.

**This is a SHADOW record, not a validated strategy.** Every entry carries an
ASSUMED edge (`SizingPolicy.max_assumed_edge` x conviction, scaled to a 20-day
hold). Paper P&L is evidence about the ranking and must not be quoted as a
measured edge.

## Pieces

| File | Role |
|---|---|
| `jarvis/providers/broker/webull_paper.py` | The paper broker. Refuses to construct unless every account its keys see is marked paper, exactly one exists, and the keys are not the market-data pair. Own token dir: `conf/paper/`. |
| `jarvis/execution/engine.py` | `ExecutionMode.PAPER`: submits only to a verified `WebullPaperBroker` (type-checked), waives only the "not APPROVED_LIVE" blocker. Risk, freshness, broker review, breakers still refuse. |
| `jarvis/apex/paper.py` | Pure strategy: targets, rebalance plan, entry/exit proposals, limit orders. Cannot place anything. |
| `scripts/run_paper_apex.py` | The runner. Plan-only by default; `--execute` sends. |

## Schedule (Windows tasks, weekdays)

- **JARVIS paper trade**: every 15 min, 09:45-15:45 ET (`--execute --intraday`).
  First run of the day re-ranks and rebalances; later runs reprice stale
  orders, check stops and retry today's cached targets. No intraday re-rank:
  the inputs do not move intraday.
- **JARVIS paper snapshot**: every 5 min, 09:30-16:30 ET, read-only; redraws
  `data/paper/dashboard.html`.

## What a run does (original weekly design, superseded by the schedule above)

1. Stop check on every held name, every run: exit on stop or 28-day time stop.
2. Weekly (7 days since last rebalance, `--force` overrides): rank with the APEX
   scorecard, audit the top 3N, drop share-count mismatch/unverified and stale
   names, take the top N of what is left. Unaudited names are never eligible.
3. Regime from the deterministic classifier with today's live Webull prices
   appended, stamped with the oldest live quote behind it.
4. Exits for names that left the targets, then entries through the full
   `DecisionEngine` walk. Webull `preview_order` is the BROKER_REVIEW gate.
   Quantity = min(RiskManager's, equal-weight). Account re-read after each order.

## First dry run (2026-09-23, notional $100k, no paper account)

Targets NMM TAL CRMD GSL MTCH DEC CNX B PAA XYF; KNTK excluded (share count
0.440). Regime neutral, x0.75. RiskManager approved 2-6% per name (risk-per-
trade cap), not the 9.5% equal weight. NMM, GSL, XYF refused on quote freshness
(15s budget; thin names) -- correct, not a bug.

## Not done yet

- **Paper account label unknown.** `PAPER_MARKERS` is a guess; the broker fails
  closed and prints the labels it saw. Widen it by hand after seeing them.
- **Balance/position field names unverified** against a live paper response;
  the parser is tolerant and raises naming the fields it saw.
- **Fill confirmation / reconciliation** is not wired. Orders are DAY limits;
  an unfilled one simply expires.
- **Not scheduled.** Invariant 5 keeps it out of the scheduler; it needs its own
  Windows task (daily, ~10:00 ET).
- Running from this worktree needs `--data-root`, `--env-file` and
  `--market-token-dir` pointed at the main checkout; after merge, none do.

## Web app (http://127.0.0.1:8765)

The web app is `scripts/paper_live.py`. The Windows task "JARVIS paper live" is Disabled (checked 2026-12-13). Tabs: Paper
book, Real money (Robinhood live via MCP read-only; Fidelity from the Positions
CSV in Downloads), Market (APEX top 25, regime, SPY 200-day filter), News
(Finnhub), Backtest (templates, every run logged to
`data/research/exploratory_runs.jsonl` as EXPLORATORY).

"Ask JARVIS" runs Claude Code headless with FULL access (operator choice,
2026-09-23) in this worktree, except the Robinhood order-placing, cancelling
and exercise tools, which are removed via `--disallowedTools`
(`scripts/web_features.py:BLOCKED_TOOLS`). POSTs need a per-start token that
only the served page carries, the Host header must be 127.0.0.1/localhost
(DNS-rebinding guard), and a foreign Origin is refused.

Residual risk, stated plainly: with shell access an agent could in principle
write code that reaches a broker directly. The system prompt forbids it and
JARVIS's live-trading authorizations are all off, but the tool block is the
only hard stop, and it covers the MCP connector, not arbitrary code.
