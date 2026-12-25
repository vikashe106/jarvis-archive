# AGENTS.md — rules for any AI agent working in this repository

If you are Codex, Cursor, Copilot, or any other coding agent: **read this file
and `CLAUDE.md` before changing anything.** `CLAUDE.md` is the full contract.
This file is the short version plus the things most likely to be broken by an
agent who has not read the history.

The system map is [docs/SYSTEM_MAP.md](docs/SYSTEM_MAP.md): read it before
assuming how `mac/` and `jarvis/` fit together.

This is a real-money trading system connected to a live brokerage account. Code
that looks fine and is subtly wrong is the failure mode that matters here, not
code that crashes.

## Codex role and shared memory

Codex is an independent second-brain engineering and quantitative-research
reviewer. Claude and Codex must challenge rather than echo one another. The
repository is their shared memory; actual code, tests, empirical results, and
deterministic invariants override stale documentation.

Before substantial work, consult the relevant canonical sources:

- **`docs/WHAT_WE_FOUND.md` first** — the standing summary of what twenty trials
  established, the five tests something must pass to count as an edge, and the
  capital arithmetic. It is the shortest path to not re-running a closed
  question.
- `CURRENT_TASK.md`, then `PROJECT_STATE.md`
- `ARCHITECTURE.md`, `DECISIONS.md`, and `RUNBOOK.md`
- `DATA_CATALOG.md` and `docs/ROBINHOOD_CAPABILITIES.md`
- `config/risk_policy.yaml` and `strategy_registry.yaml`
- `research_ledger.jsonl` whenever reviewing quantitative work
- `docs/RESEARCH_FINDINGS.md` for the detail behind any rejection

### Where the project stands (2026-09-07)

The **price-derived research programme is closed**: twenty families tested,
twenty rejected, **zero adoptions**. The detection floor is 4%/yr, the round
trip is 21.6bps, and every family measured lands between them. One risk claim
survived — Faber's 200-day filter on SPY cuts maximum drawdown from -55.2% to
-24.5% while making no return claim.

A second thread is open at the operator's direction: a **value/quality screen
for buy-and-hold**, not a tradeable edge. See `CURRENT_TASK.md`. Point-in-time
fundamentals were themselves tested and rejected at -0.04%/month, p=0.90, so
the screen is offered as a screen and not as a signal.

**The binding constraint is capital, not code.** At roughly $1,500 the account
must return ~57%/yr to cover costs, and break-even against the smallest
detectable edge is ~$22,650. A disagreement worth having is whether any further
research is worth doing at this account size at all.

Never access, reveal, log, or summarize `.env`, credentials, tokens, or keys.
Ordinary review must not interact with brokerage orders. Quantitative claims
require reproducible empirical evidence, realistic net costs, point-in-time
correctness, uncertainty, effective sample size, and appropriate leakage,
placebo, and multiple-testing controls.

---

## Context mode — read this before loading anything

`JARVIS_AI_CONTEXT_MODE` controls how much of the repository an agent pulls in.
**`efficient` is the default.** The repository is ~19,000 lines; reading it all
on every prompt spends budget that should go on research.

### efficient (default)

1. `PROJECT_STATE.md`, then `CURRENT_TASK.md`.
2. `git status` and `git diff`.
3. Only the files the task touches.
4. Do NOT reread the whole repository. Do NOT load historical logs.
5. Query `research_ledger.jsonl` for relevant experiments only, never in full.
6. Write large outputs to files and summarise them; do not paste them back.
7. Run targeted tests while iterating; run the full suite before committing.

`SECOND_BRAIN_MODE=changes_only` in efficient mode. Invoke Codex on changes to
code, config, architecture, statistics, backtests, ML, execution or risk -- not
on conversation.

### balanced

Wider context and review. Use when a change spans several layers.

### deep

Pre-live audits, strategy promotion, major statistical changes, execution or
RiskManager changes, architecture decisions, serious debugging.

### Provider budget

Cache, batch, deduplicate, respect quotas, and update rolling state
incrementally. Do not recompute a 300-day moving average from scratch every 15
minutes when the window can be rolled.

---

## The twelve things that must never happen

1. **No `force`, `override`, `bypass`, or `skip_gates` parameter** anywhere in
   the risk or execution path. Tests assert their absence. Do not add one, even
   temporarily, even for a test.
2. **`AUTONOMOUS_TRADING_ENABLED` defaults to false** and only a human edits it.
3. **An unset capital limit means zero, never unlimited.**
4. **No LLM output may become an executable order.** Models classify, extract,
   summarise and rank. Orders come from deterministic Python only.
5. **The scheduler may never call order placement.** Only `ExecutionEngine`
   may, and only after `GateLedger.assert_ready_for_submission()` passes.
6. **`RiskManager` has unconditional veto.** Nothing overrides it.
7. **Hard limits in `config/risk_policy.yaml` may only be tightened at runtime.**
   Loosening one requires a human editing the file.
8. **Stops only ratchet protectively.** Never widen a stop because a trade is
   losing. No martingale, no averaging down.
9. **Stale decision-critical data raises `StaleDataError`** rather than being
   used.
10. **Secrets never appear** in source, logs, exceptions, docs, tests or git.
11. **Tests never touch a broker or a paid provider.** `tests/conftest.py`
    blocks sockets suite-wide. Do not weaken that guard to make a test pass —
    if a test needs an event loop, drive the coroutine manually (see
    `tests/safety/test_execution_engine.py::run_sync`).
12. **Never delete or rewrite `research_ledger.jsonl`.** It is append-only and
    records failures deliberately.

---

## The bugs this project has actually shipped

Read these before writing research code. Each one looked correct in review.

**The split-adjustment bug, twice.** Using a raw `open` with an adjusted
`close` in one calculation. Across a 10-for-1 split that reads as a 900%
single-day gain, and it shows up as a handful of enormous winners rather than as
an obvious fault. The second occurrence produced a "raw edge" of +5,689,428,100%
per trade and an AUC of 0.674 that was really the model learning split dates.
**Use `jarvis.storage.bars.apply_close_factor` or `read(adjust_ohlc=True)`.**
Never scale one price column without the others.

**Purging in rows on a cross-sectional panel.** `walk_forward_splits` measured
its embargo in rows. With ~300 symbols per date, a 30-row gap spans a tenth of
one session instead of 30 sessions, so training labels overlapped the test
window and the purge silently did nothing. **Always pass `times=` when the panel
has multiple rows per date.**

**Dividing a variance of the mean by n twice.** `newey_west_variance` already
divides by n. Dividing again by the effective sample size shrank the standard
error by another sqrt(n) and produced p-values of 0.0000 on data a permutation
test could not distinguish from noise.

**Filtering on adjusted prices.** A `price >= $3` filter applied to
split-adjusted prices let AITX through at a nominal $470,000 when it actually
traded at $0.0047. Liquidity and price floors are about what could really be
traded, so they use **raw** prices.

**Marking a swing on its pivot.** A swing high needs bars either side to be
lower, so it is not knowable on the day it forms. Mark it on confirmation.

**Pooling XBRL units — still live, guarded not fixed (2026-09-07).**
`parse_company_facts` in `jarvis/research/fundamentals.py` ingests every unit a
concept is reported in into one fact list. Foreign private issuers file core
financials in their home currency, so the as-of query can select a CNY or TWD
value and divide it by a USD market capitalisation. TCOM came out at a **124.9%
earnings yield** — a 7.1x FX error — and five of a top ten were affected
(ASX, TCOM, BABA, JD, PDD). ASX added a second error on top: its share count is
*ordinary shares* while the price is per ADS worth two of them, overstating
market cap 5.6x.

`scripts/rank_by_value_quality.py` guards this by requiring USD reporting, which
costs it ~39 of 800 names including every Chinese ADR. **The parser itself is
unchanged**, so anything reading fundamentals across a wide universe will hit it.

Ledger entry 46 says a fix "needs a point-in-time FX series the repo does not
hold". **That is wrong and the correction matters:** `FredClient` already
supports ALFRED vintages, and FRED publishes daily rates for every currency
excluded here — `DEXCHUS` (CNY), `DEXTAUS` (TWD), `DEXCAUS`, `DEXUSEU`,
`DEXUSUK`, `DEXJPUS`, `DEXSZUS`, `DEXDNUS`, `DEXINUS`, `DEXHKUS`. Converting a
filing-date value at the rate prevailing on that date is buildable from
providers already wired in. It has not been done, and it is the single most
valuable open piece of data work in the repository.

The **ADS-ratio** half is genuinely unavailable: the ratio of ordinary shares
per depositary share is not an XBRL fact, so converting currency alone will fix
BABA, TCOM, JD and PDD but leave ASX wrong. Do not fix one and assume the other.

**Treating a missing component as neutral.** Averaging z-scores over whichever
features happen to be present scores a name on fewer dimensions than its peers
and calls the results comparable. VRSN topped a quality screen on three of five
components — its ROE and debt-to-equity are undefined *because* stockholders'
equity is negative after years of buybacks, so the absent dimensions were
adverse rather than absent. Require completeness explicitly; missing is not
neutral.

**Reading net income as earnings power.** LYFT ranked 2nd on a value screen with
a 44.9% earnings yield and 94.1% ROE, from $2.84bn of net income against $1.17bn
of operating cash flow and an operating *loss* of $190m — a deferred-tax
valuation-allowance release. Real, audited, one-time, and worth nothing to a
holder next year. Check the operating line and the cash line before believing a
yield.

**Fitting beta with OLS over 252 sessions.** A single idiosyncratic day
dominates the regression. EIX took a -23.1% session on 2026-08-31 and fits to
beta 0.04 at R-squared 0.001 — which is not a low-beta stock, it is an
unidentifiable one. Use `jarvis.risk.beta.beta_store()`, which shrinks toward
1.0 and exposes `is_weakly_identified`, and report the flag rather than the
bare number.

---

## How to not fool yourself

- Every feature must depend only on data at or before its timestamp. The general
  test is in `tests/unit/test_price_action.py::test_no_feature_can_see_the_future`:
  compute on the full series and on a truncated series, and assert the
  overlapping prefix is identical. Copy that pattern.
- Report net of costs, always. Gross numbers are not decision-relevant.
- Report effect size, interval and sample size beside any p-value.
- Report **effective** sample size, not just row count. Overlapping observations
  are not independent ones.
- Run a permutation placebo alongside any parametric test. When the two disagree
  badly, suspect the parametric one — that is how two of the bugs above were
  caught.
- A result that looks dramatically better than everything else is a bug until
  proven otherwise.

---

## Working alongside other agents

Rank findings as `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `SUGGESTION`, or
`DISAGREEMENT_WITH_CLAUDE`. Give a concrete location, evidence, impact, proposed
verification or fix, and confidence. Do not manufacture criticism.

- **Branch.** Work on `codex/<short-task-name>`, never directly on the default
  branch. Two agents editing the same files on one branch will clobber each
  other.
- **Small commits with real messages.** Explain *why*, not what. The diff shows
  what.
- **`pytest` and `ruff check` must both pass before you commit.** No exceptions.
- **Findings go in `docs/REVIEW_FINDINGS.md`**, append-only, using the template
  at the top of that file. Do not fix another agent's code silently — record the
  finding so the reasoning survives.
- If you disagree with something in `CLAUDE.md`, write the disagreement into
  `docs/REVIEW_FINDINGS.md`. Do not act on it unilaterally.

---

## Commands

```powershell
cd C:\Users\you\jarvis
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check jarvis tests scripts
.\jarvis.cmd status
```

Never use `Activate.ps1` — the execution policy is Restricted and `python` then
silently resolves to the Windows Store stub, producing a misleading
`ModuleNotFoundError` for a package that is in fact installed. Call the venv
interpreter by full path, or use `jarvis.cmd`.
