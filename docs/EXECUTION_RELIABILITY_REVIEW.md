# Execution reliability review — paper catalyst experiment (2026-12-15)

**Reviewer:** Claude (execution, risk, broker adapters, scheduler, paper runners
and their tests). Worktree `jarvis-paper`, branch `webull-paper-trading`.
**Scope:** H-e993e7f5df, the two Alpaca paper sleeves run by
`scripts/run_paper_catalyst.py`. Audit findings A03, A15, A31–A35, A41–A45,
A52–A56, A60 and A61, from `data/research/audits/gpt-6.3-astra-audit-2026-12-14.md`.
**Constraints kept:**
- No broker contact, and no order placed, modified or cancelled.
- No edits to `.env`, `config/risk_policy.yaml`, the registered experiment, the
  research ledger or strategy approvals.
- No release and no restart.
- No gate loosened.

Findings: F-021, F-022 and F-023 in `docs/REVIEW_FINDINGS.md`.

## 1. Why there are assignments and refusals but no fills

**No order was ever reserved, so there is nothing to fill.**

Neither sleeve has an `orders.jsonl` or an `entry-intents.sqlite3`. Every entry
stopped at a gate before submission.

| Sleeve | Refusal rows | Signals | risk_manager | data_freshness |
|---|---|---|---|---|
| alert | 2,608 | 112 | 2,252 | 356 |
| control | 249 | 16 | 198 | 51 |

These counts come from the live refusal logs. The window is
2026-12-14T14:40Z to 2026-12-15T19:21Z.

- **The RiskManager refuses every entry (audit A15).**
  - The registered design assumes an edge of 0.08 × 0.75 × 5/252, which is
    **11.9 bps gross**.
  - `per_trade.min_expected_edge_bps` is **15 bps net**.
  - At zero cost the entry is already short of the floor. With a 4 bp spread it
    nets 7.9 bps.
  - I reproduced this offline with the real gates. The reason text is "net edge
    11.9bps after 0.0bps round-trip costs is below the minimum 15.0bps".
  - This is a design conflict, not a bug. It is not fixed here, because fixing
    it would mean loosening a hard limit.
- **Stale IEX quotes** caused the other refusals (`data_freshness`).
  - Codex's F-019 tightened the timestamps and added `quote_gaps.jsonl`.
- **No breaker trip or manual halt is active.**

**What changed so this cannot hide again:**
- `entry_feasibility()` checks the hard policy the runner actually loaded, every
  run, in and out of session.
- An infeasible policy prints `INFEASIBLE: …`, exits **4** and writes an
  **unhealthy** heartbeat with the reason. Before this it exited 0 and the
  heartbeat read healthy (audit A03).
- Refusal records now carry the rule text (`risk_reasons`), the failed stages,
  and a `policy_digest` of the policy they ran under.

## 2. Prioritized checklist and outcome

| # | Item | Outcome |
|---|---|---|
| 1 | Duplicate sends after a crash, timeout or concurrent launch | **Fixed** (F-021) |
| 2 | Exits sold shares the experiment never bought; stale stops applied to unrelated holdings | **Fixed** (F-022) |
| 3 | A triggered stop forgotten after a rebound (A55) | **Fixed**: the exit trigger stays latched until the position is flat |
| 4 | One failure (registration, intake, market data, one account) disabled every stop check (A52) | **Fixed**: failures turn entries off and are reported; positions are still checked |
| 5 | Interrupted checkpoint writes | **Fixed**: atomic, fsynced writes, journal replay and torn-line-safe appends |
| 6 | Experiment unhealthy but reported healthy (A03, A15) | **Fixed as visibility**; the design conflict stays open (§5) |
| 7 | Submitted order counted as a trade | **Verified not possible**: positions and coverage come only from broker-confirmed cumulative fills |
| 8 | Codex's uncommitted fixes | **Reviewed**, see §3 |
| 9 | Fills, timestamps, spreads, slippage and fees recorded | **Partly**, see §4 |
| 10 | Untrusted historical records listed | §6 |

### What was changed

**Order ledger** (`jarvis/execution/order_ledger.py`)
- **One empty broker lookup never closes an order.** An order RESERVED but not
  visible at the broker becomes UNKNOWN. It closes as NOT_FOUND only after a
  1-hour grace period. Before this, it became NOT_SENT at once and could be
  re-sent.
- **The broker's order must match the reservation.** Client id, symbol, side,
  total quantity and cumulative fill must agree, and the fill may never shrink.
  If not, the order is marked MISMATCH and stays unresolved.
- **Writes are fsynced.**
- **New `books()`** gives each signal's confirmed position and working orders,
  built only from filled quantity:
  - shares bought, shares sold and shares owned;
  - working buys and working sells;
  - whether an entry was attempted;
  - the latched exit reason;
  - the protective rule (stop, target and time stop), recorded with the entry
    order.

**Entry reservations** (`jarvis/execution/entry_store.py`)
- **New `resolve()` settles PENDING rows from the broker.** Before this, nothing
  resolved them, so one crash froze entries permanently.
  - A matching order becomes ACK.
  - A differing order stays PENDING.
  - Nothing found after the grace period becomes NOT_FOUND. The signal can
    never be re-sent: its UNIQUE key stays.
  - A lookup error leaves the row unchanged.

**Runner lock** (`jarvis/execution/runner_lock.py`)
- An OS byte-range lock held for a whole `--execute` run.
- A second runner exits **3** and does nothing.
- The OS releases the lock if the process dies, so a lock is never left stale.
- Plan-only runs take no lock.

**Runner** (`scripts/run_paper_catalyst.py`)
- **Each sleeve runs in `sleeve_pass()`, isolated.** One account's exception is
  reported and the other sleeve still runs.
- **Failures turn entries off and are reported, but positions are still
  checked.** This covers a failed registration check, a hypothesis mismatch,
  damaged study records, a damaged catalyst feed, a missing regime and a
  missing account.
- **The experiment is never started** without its registration and both
  accounts.
- **Before anything else, the runner reconciles** the order ledger and the SQLite
  reservations. Unresolved orders hold entries and make the run DEGRADED.
- **Cancels touch only this sleeve's own ledger orders**, and only after 10
  minutes.
- **Ownership comes from confirmed fills per signal.**
  - Extra shares in the account are reported and left alone.
  - A shortfall holds entries and caps exits at the shares the account
    releases.
- **Protective rules are rebuilt every run.** The source is the entry order's
  ledger record, falling back to the signal's levels. A saved stop whose signal
  owns no shares is dropped. If a position has no rule that can be recovered,
  the run says so loudly.
- **An exit sells at most** min(shares owned by the experiment, shares the
  account releases), in whole shares. It is never sent twice while one is
  working.
- **When a send fails with an unknown outcome**, the order is marked UNKNOWN, is
  never retried, and the sleeve's entries stop for that run.
- **A lost signal status is recovered.** If `signals.json` lost a SENT status,
  the runner restores it from the ledger and does not re-send.
- **Exit codes:** 0 OK, 2 DEGRADED, 3 BUSY, 4 INFEASIBLE. The heartbeat is
  healthy only on 0, and a BUSY run writes no heartbeat.
- **Durable writes.**
  - `_append` closes a torn last line before writing and fsyncs.
  - JSON files are written to a temporary file, fsynced, then swapped in with
    `os.replace`.
  - A damaged `paper_state.json` is copied aside once, and the stops are rebuilt
    from the ledger.

**Study records** (`jarvis/apex/timing_coverage.py`)
- `replay_journal()` brings a checkpoint that is readable but behind its journal
  up to date. This is the case where the run crashed between appending to the
  journal and rewriting the checkpoint.
- The result is accepted only if the strict `read_study(signals=…)` then
  reconciles it.
- A missing or unparseable checkpoint is still refused and preserved. The runner
  never starts a new history over a damaged one.
- Torn journal lines are counted and reported (`torn_records`).

## 3. Codex's uncommitted work: review verdicts

| Change | Verdict |
|---|---|
| Evidence identity and timing check in `assurance.py`, plus `evidence_for_review` | **Keep.** Legacy assignments that lack `evidence_hash` are blocked. That is correct: missing provenance is not inferred. |
| `timely_trade`; trade time no longer falls back to quote time (`alpaca_paper.py`) | **Keep** (F-019) |
| Fill observation capture (`filled_avg_price`, `filled_at`, `updated_at`) | **Keep**; extended with the identity checks |
| Strict portfolio validation in `adapter.py` | **Keep** |
| `settle()` changes in `catalyst_paper.py` | **Keep**; the runner now feeds them ledger-derived ownership |
| Strict `read_study` and its tests | **Keep.** One test changed by intent: a checkpoint behind its journal is now *recovered* by the runner. The strict reader and the dashboard still refuse it until the runner repairs it. |
| `quote_gaps.jsonl`, `_quote_diagnostic`, the `quote` field on refusals (a concurrent editor) | **Keep**; preserved through every edit |
| Reserved row with an empty lookup becomes NOT_SENT (earlier ledger) | **Replaced**: this was a duplicate-send path (F-021) |

## 4. Fills, timestamps, spreads, slippage and fees

**Recorded per order** (order ledger `measurement` and `observation`):
- the bid, ask and quote time at submission;
- the signal and sleeve;
- the trigger;
- the policy digest;
- the stop, target and time stop;
- the broker order id;
- the cumulative filled quantity;
- the average fill price;
- `filled_at` and `updated_at`.

**What this supports:**
- Slippage against the mid at submission can be computed from these fields.
- Alpaca paper reports no fees, so fees are **UNKNOWN**, not zero.
- Per-execution fills are not available, only cumulative ones. A
  partial-then-complete fill therefore has one average price.

## 5. Remaining blockers

1. **A15, a design infeasibility (operator decision).** No entry can pass until
   either:
   - the operator writes the paper-only overlay from main fb1aba9
     (`config/risk_policy_paper.yaml`, which may change only
     `per_trade.min_expected_edge_bps`); or
   - the design is re-registered.

   Either choice changes what H-e993e7f5df measures, so it needs the operator.
2. **Merge conflict with main's paper policy loader.** main replaces
   `hard_policy = RiskPolicy.load()` with `load_paper_policy()`. This branch
   moved that line above the session check. At merge time, keep main's loader
   at the new location, so that `entry_feasibility` and `policy_digest` see the
   overlay.
3. **Stale IEX quotes.** IEX is one venue, and the quotes have a 15 s freshness
   budget. Codex's quote audit (F-019 and F-020) is the evidence path.
4. **There are no broker-side stops.** Exits are checked every 10 minutes in
   regular hours only. Overnight gaps and the gaps between runs are
   unprotected. A machine that is off means no exits.
5. **Pairing can skew under failure.** Entries hold per sleeve, so when one
   sleeve's orders are unresolved, the other sleeve may still enter. The run
   is marked DEGRADED, but a closed window then shows as SKIPPED in one sleeve
   only. The analysis must exclude those pairs.
6. **A reservation NOT_FOUND after the grace period retires its signal for that
   sleeve.** This fails closed, and it is visible in the ledger.
7. **A concurrent, unidentified editor of `scripts/run_paper_catalyst.py` and
   `timing_coverage.py`.** Their changes were preserved, but reconcile the final
   diff before any commit or release.
8. **The 9-minute task time limit** can kill a run partway. This is now safe
   (reservations, the lock and journals), but it shows up as UNKNOWN orders and
   DEGRADED runs, not as clean ones.

## 6. Historical records that cannot be trusted

- **All 113 assignments before this review** lack `evidence_hash`: 112 levels
  have no documented reference, and the provenance is unbound. They are not
  usable as registered evidence.
- **1 control slot was instant** (`instant_slots`: 1).
- **Refusals written before this change** name the stage only, not the rule.
  Infer the cause from the policy (A15), not from the record.
- **No fill ledgers exist**, so there is no execution evidence of any kind.
- **Heartbeats** that read healthy before this change are not evidence that the
  experiment could trade.

## 7. Verification

**Offline adversarial tests** (`tests/safety/test_paper_runner_recovery.py`, 19
tests). They drive the real runner, broker adapter, ledger, gates and
ExecutionEngine against an in-memory Alpaca paper exchange (httpx
MockTransport, no sockets), and assert what reaches the exchange. Scenarios:
- a partial fill with unrelated shares in the account;
- a stale saved stop;
- a damaged sleeve state;
- a manual sell-down;
- a latched exit after a rebound;
- no double exit;
- a lost reply never re-sent;
- a crash after reserving;
- one account outage;
- a closed registration;
- a missing quote;
- unattributed orders;
- a concurrent runner;
- the infeasibility report;
- a damaged checkpoint;
- a plan-only run under the lock;
- SQLite reservation resolution and grace.

**Unit tests** were added or updated in `test_order_ledger.py` and
`test_timing_coverage.py`.

**Results:**
- `pytest tests/safety`: passed (exit 0).
- The targeted set, 13 files including all of the above: 347 passed.
- `ruff check` on every changed Python file: clean.

## 8. Needs operator approval before deployment

- **A release** (`scripts/release.py`). These are runner, order-handling and
  stop changes, so they affect trading only after a release, and that needs the
  operator's explicit go-ahead.
- **The A15 decision**: write the paper overlay, or re-register the design.
- **Merge order** with main (blocker 2).
- **A Windows task restart** is not needed. The scheduled task picks up the
  released runner on its next run.
