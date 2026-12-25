# REVIEW_FINDINGS.md — the handoff between agents

Append-only. Each finding gets an entry. Do not delete entries, and do not edit
someone else's — add a follow-up entry underneath instead. Same discipline as
`research_ledger.jsonl`: the record of what was wrong is as valuable as the fix,
and a finding that quietly disappears teaches nobody anything.

## Template

```
### F-00N — <one-line summary>

- **Raised by:** codex | claude | human
- **Date:** YYYY-MM-DD
- **Severity:** critical | high | medium | low
  - critical = could lose money or violate a safety invariant
  - high     = produces a wrong research conclusion
  - medium   = wrong but self-evident when it happens
  - low      = style, clarity, or a latent risk
- **Location:** `path/to/file.py:LINE`
- **Claim:** what is wrong, in one or two sentences.
- **Evidence:** the failing case. Concrete inputs and the wrong output, or the
  test that fails. A claim without evidence is a hypothesis, not a finding.
- **Status:** open | accepted | disputed | fixed
- **Resolution:** filled in when closed, with the commit hash.
```

## What each agent is best pointed at

This is a division of labour, not a rule. Both agents can do both.

**Adversarial review of research code** is the highest-value use of a second
agent on this project. The repository has shipped the same split-adjustment bug
twice, and both times it passed review because the symptom was "a few unusually
good trades" rather than an exception. A reviewer specifically hunting for
look-ahead, leakage and silent data corruption is worth more here than one
writing new features.

The four questions worth asking of any research file:

1. Does every feature depend only on data at or before its own timestamp?
2. Are all price columns adjusted by the same factor?
3. Is the purge measured in the same unit as the label?
4. Would this filter behave differently on raw versus adjusted prices?

**Well-specified implementation** is the other good use: a module with a clear
contract and tests already described. Ambiguous design work goes badly when
split across agents, because both make reasonable and incompatible choices.

## Findings

<!-- Append below. Newest last. -->

### F-001 — example entry, delete once a real one exists

- **Raised by:** claude
- **Date:** 2026-09-02
- **Severity:** low
- **Location:** `docs/REVIEW_FINDINGS.md`
- **Claim:** This file needs at least one entry so the format is unambiguous.
- **Evidence:** An empty template is read differently by every reader.
- **Status:** fixed
- **Resolution:** This entry.

### F-002 — Entry approval could authorize different terms

- **Raised by** Codex, 2026-12-12. **Severity** critical. **Status** accepted, patched locally.
- **Location** `jarvis/execution/engine.py:650` at 949c774.
- **Evidence** Offline submitter spies accepted changed symbol, side and strategy and a size changed after approval. Tests in `tests/safety/test_execution_engine.py` exercise intent substitution, changed approvals, stale inputs, journal failure, lost acknowledgement and restart.
- **Resolution** Bind economics, decision, mode, account and dispatch conditions. Require durable entry reservation. Preserve mandatory exits on journal failure. Production acknowledgement and reconciliation wiring remain unverified.

### F-003 — Account pooling, phantom capital and incomplete risk

- **Raised by** Codex, 2026-12-12. **Severity** critical. **Status** accepted, patched locally.
- **Location** `scripts/run_scheduler.py:66`, `mac/trade_proposal.py:261`, `mac/jarvis_bridge.py`, `jarvis/portfolio/xray.py:203` at 949c774.
- **Evidence** Account order could determine selection. A missing balance could become 10,000 dollars. A holding without history dropped out of covariance. See `mac/tests/test_jarvis_bridge.py` and `tests/unit/test_portfolio_xray.py`.
- **Resolution** Explicit roles, source dates and reconciliation, separate reported coverage and subset analytics. Verify live field semantics and any remaining independent Mac readers.

### F-004 — Open sells mistaken for protective stops

- **Raised by** Codex, 2026-12-12. **Severity** critical. **Status** accepted, patched locally.
- **Location** `scripts/run_scheduler.py:73,310` at 949c774.
- **Evidence** A plain open sell limit satisfied the original check. See `tests/safety/test_stop_coverage.py`.
- **Resolution** Shared conservative coverage checks in `jarvis/portfolio/protection.py`. Ambiguous orders stay unknown. Regular-session coverage does not protect against overnight gaps.

### F-005 — Unsupported numeric claims passed the checker

- **Raised by** Codex, 2026-12-12. **Severity** high. **Status** accepted, patched locally.
- **Location** `jarvis/research/note.py:293,297` at 949c774.
- **Evidence and resolution** See `docs/audit-evidence.md`. Metric-specific signed checks and report integrity checks implemented. Some source clocks and formula inputs remain unavailable.

### F-006 — False data health, duplicated event evidence and incomplete attribution

- **Raised by** Codex, 2026-12-12. **Severity** high. **Status** partially resolved.
- **Location** `scripts/collect_events.py`, `jarvis/research/context.py:262,353`, `jarvis/storage/event_archive.py`, `scripts/run_scheduler.py:504,832` at 949c774.
- **Evidence** Synthetic provider timeouts returned success. A repeated event without first-seen time produced a zero-width interval. Missing benchmark sessions changed endpoints. Nearby filings could verify unrelated headlines. An unknown regime could exit without recording abstention.
- **Resolution** See `tests/unit/test_research_followup.py`, `test_context.py` and `test_event_archive.py`. Counterfactual close-based outcomes only. A crash after writing the log and before sending an alert can still lose delivery. Implement channel-specific receipts before relying on notification delivery.

### F-007 — Retired Windows path and broad history coverage

- **Raised by** Codex, 2026-12-12. **Severity** high. **Status** partially resolved.
- **Location** `scripts/run_scheduler.py:377` at 949c774, `scripts/install_scheduled_task.ps1:65-104`, `scripts/paper_trade*.cmd`.
- **Evidence** The scheduler called the retired provider and accepted exit code 1. The installer replaces an existing task and defines a repeating time trigger despite a logon comment. Both paper trade wrappers include the paper execute flag. Actual installed actions are UNKNOWN.
- **Resolution** A bounded EODHD research store replaces that call in the worktree. No broad operational refresh or desktop deployment is claimed. Run `scripts/audit_windows.ps1` before changing Windows jobs. Preserve the web app.

### F-008 — Historical findings require qualifications

- **Raised by** Codex, 2026-12-12. **Severity** high. **Status** partially resolved.
- **Location** `research_ledger.jsonl` entries 45, 48, 56 and local entries 67–68.
- **Evidence and resolution** See `scripts/import_mac_ledger.py` and `tests/unit/test_import_mac_ledger.py`. Immutable correction links and qualified standing docs preserve original records. Downstream consumers still need a dependency audit. No new verdicts.

### F-009 — Independent acceptance review of the Codex patch (Mac)

- **Raised by** Claude (independent acceptance), 2026-12-12. **Severity** medium. **Status** partially resolved, uncommitted.
- **Scope** The patch applies cleanly to 949c774 and is present exactly once in this worktree. Defects E1 (live submit accepted a changed symbol, side, strategy, post-approval size or unverified account), C1 (missing bankroll defaulted to 10,000), X1/X2 (unpriced or short-history holdings still produced account totals, volatility and beta), N1 (sign-flipped, peer-derived and mixed-UNKNOWN numbers passed the checker), L1/L2 (repeated or late-published events were measured), A1 (archive gate passed without a week distribution), S2 (a sell limit counted as a stop) and O1 (a full collection outage exited 0) were reproduced on base and refused on the patch.
- **Gates** Package suite: 2,568 passed and 2 failed (`tests/safety/test_reference_maps_present.py`) before this entry. The failures are BLOCKED BY DATA: no dated liquid-universe parquet exists on this Mac, and no snapshot was fabricated. Mac suite: 588 passed. Ruff: 51 findings in `jarvis tests scripts`, down from 76 at base. Policy audit: 53 fields, 51 read. `git diff --check` is clean.
- **New finding A** `jarvis/execution/entry_store.py:63` `reconcile` has no production caller. One ambiguous entry blocks new entries on that account permanently. This fails closed and is not fixed here, because the only caller would be the retired Webull paper runner.
- **New finding B** Alerts were sent once per event with no receipt. A failed push was lost. **Resolution** `jarvis/alerting/outbox.py`, tested in `tests/unit/test_alert_outbox.py`. Wired into `catalyst_watch` (catalyst and macro alerts) after operator go-ahead on 2026-12-12; tested offline in the same file. The APEX scan alert is not yet routed through it.
- **Reproduced** `offline-replay.json` (received 2/0/3, matured 0/3/0, restart 0/0/0; net 0.00784, 0.04784 and 0.19784 after 21.6 bp). Hypothesis registry: 29 distinct, 24 rejected, 2 supported, 2 pre-registered, 1 inconclusive. H-b0017b2582 and H-012efbe387 are unchanged. Nothing was registered.
