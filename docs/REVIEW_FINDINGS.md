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

### F-010 — A responsive app hid disabled account monitors

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** critical
- **Location** `jarvis/execution/engine.py:903`, `scripts/paper_live.py:772`, `scripts/web_features.py:2252`
- **Claim** The three account safety jobs could be disabled without an entry veto based on their health. The web status path could itself trigger an account read.
- **Evidence** The Dec 15 04:54 UTC scheduler snapshot shows all three disabled since Nov 6. A local replay reported all three and the independent drawdown trip. See A01 and A125 in the Dec 14 audit and the regression fixtures in `tests/safety/test_readiness.py`, `tests/safety/test_execution_engine.py` and `tests/unit/test_web_markets.py`.
- **Status** open. A worktree correction awaits independent review and operational recovery. See [the handoff](RELIABILITY_HANDOFF.md) for related changes and remaining checks.

### F-011 — Later filings could alter an earlier restatement feature

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** `jarvis/research/fundamentals.py:403`
- **Claim** Comparing versions without the feature cutoff, unit and period start can attach a later correction or a different measurement to a historical observation.
- **Evidence** Audit A119 and the dated filing regression in `tests/unit/test_audit_research.py`. A later filing must leave the earlier flag unchanged.
- **Status** open. The worktree restricts eligible versions. No historical panel has been rebuilt or validated.

### F-012 — A loss monitor could certify a zero loss after losing its references

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** critical
- **Location** `jarvis/risk/loss_limits.py:336`, `jarvis/providers/broker/adapter.py:136`, `scripts/run_scheduler.py:199`
- **Claim** The previous job observed the new balance before validating the history. Damaged marks could turn a drop from 100 to 80 into three zero changes. The adapter collapsed missing totals into zero. External transfers could distort comparisons in both directions.
- **Evidence** A05 and A06 in the Dec 14 audit. The legacy Nov 6 marks lack an account, peak time and latest measured balance. The recorder shows a possible withdrawal the same day. In `tests/safety/test_loss_recovery.py` a lost baseline stays unavailable, a valid prior mark of 100 followed by 80 trips three limits over a weekend, and zero is distinguished from missing data. Reported transfers invalidate a nominal comparison until reconciliation.
- **Status** open. The patch and the change to carry overnight risk into session and week limits require review. No operational reconciliation or deployment. A complete, independently reconciled external-flow series remains unavailable.

### F-013 — The scheduler could exit successfully after failed persistence or disabled safeguards

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** `jarvis/scheduler/loop.py:360`, `scripts/run_scheduler.py:1237`, `jarvis/readiness.py:32`
- **Claim** The runner discarded checkpoint failures and returned success regardless of monitored account health. An unreadable file could let disabled jobs start again.
- **Evidence** A01 and F-010. The synthetic runner in `tests/safety/test_loss_recovery.py:163` exercises bad state, persisted disablement and simulated write failure. On the Dec 15 snapshot all three jobs still restore as disabled. A recorded success alone cannot establish current equity.
- **Status** open pending review and deployment. The proposed runner returns 1 for degraded monitoring and 2 for unsafe restore or failed checkpointing. Confirm that the actual task wrapper propagates this status.

### F-014 — A paper submission could appear as a completed trade

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** `scripts/run_paper_catalyst.py` entry and exit submissions, `jarvis/execution/order_ledger.py:147`, `scripts/paper_snapshot.py:139`, `scripts/paper_live.py:372`, `jarvis/apex/timing_coverage.py:38`
- **Claim** Acceptance at a limit gives neither the executed quantity nor the execution price. Comparing the accounts over different windows also changes the comparison.
- **Evidence** The previous runner appended trade records at submission and dropped a stop on exit submission. The synthetic ledger in `tests/unit/test_timing_coverage.py:76` exercises cancellation without a fill, partial fills, repeated observations, residual shares and misattributed exits. The chart test at line 122 catches a missing account and a zero balance. At 19:12 UTC neither local sleeve had an order ledger.
- **Status** open pending review. Capture cumulative fills against the reserved signal and keep stops until settlement. Show collection coverage only. A paired net outcome still requires execution details, costs and the registered evaluation.

### F-015 — Swing attribution needs a funded portfolio and complete holding prices

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** `scripts/attribute_swing_trend.py:37`, `scripts/neutralised_swing_test.py:74`, `jarvis/research/swing_book.py:73`, `jarvis/research/factor_model.py:255`
- **Claim** A daily series for factor attribution must reflect the actual open-to-open holding interval, cash, distributions and trading costs. Dropping an unpriced holding can preferentially remove losses.
- **Evidence** Both local replays with above_ma_300_frac, a 20-session horizon and 10% selection stopped at BNKU on 2024-07-25. Local bars jump from July 24 to Feb 20, 2025. There is no supported return for that interval. See `tests/unit/test_swing_book.py` for hand-valued portfolios and failure cases.
- **Status** open pending review. Reconstruct the missing history or document a supported corporate action and rerun both books. Require complete specified factors and report unmatched dates. This does not establish a positive or negative edge.

### F-016 — A cited catalyst and a saved experiment could lose their provenance

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** `jarvis/apex/catalyst_paper.py:231`, `jarvis/execution/engine.py:498`, `jarvis/decision/assurance.py:249`, `scripts/run_paper_catalyst.py:82`, `jarvis/apex/timing_coverage.py:93`
- **Claim** The paper review had no cited event to check. A damaged header could be read as an empty experiment and a partial feed could change assignment. Readers could also see two different checkpoint generations.
- **Evidence** All 110 assignments lacked intake fingerprints at 19:12 UTC. DGX levels recorded at 19:10:02 UTC were absent from the checkpoint through the 19:12:08 read. Both files agreed after the 19:12:21 save. Tests exercise altered citations, conflicting identities, stale trades, future dates, missing headers, damaged checkpoints, policy drift and truncated feeds.
- **Status** open pending review. Verify source identity and timing in shadow review, retain the veto for unsupported evidence, refuse new entries on inconsistent records and reconcile files before displaying coverage. Do not infer missing historical provenance. A single-writer lock and independent recovery of outstanding positions still need review.

### F-017 — An analyst or an equipment upgrade can become an assigned catalyst

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** jarvis/research/context.py lines 235–255 and jarvis/research/opportunities.py
- **Claim** Matching a mention and the word upgrade does not establish which issuer was rated.
- **Evidence** The local 113-assignment replay includes EVR alongside CLX and PIPR alongside TS. GILT has a SATCOM upgrade headline. Tests in tests/unit/test_opportunities.py cover these cases and false matches on commentary.
- **Status** open. Run python -m jarvis.research.opportunities with the data root from the paper worktree for offline replay. Inspect research/opportunities.sqlite3, table observations. Filter retrospective payloads to version review-2 and a single directory digest. Review-1 overidentified analyst actors. Count distinct event_id within study and sleeve for refusals. Absence of an assignment does not prove rejection. The current SEC directory is retrospective. Reference prices are hypothetical. This version requires the full source history and a reconciled paper checkpoint. It records neither broker executions nor forward returns. Keep registered v1 unchanged and validate new rules on unseen headlines before using them prospectively.

### F-018 — Retried refusals obscure how many opportunities were affected

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** jarvis/research/opportunity_outcomes.py and tests/unit/test_opportunity_outcomes.py
- **Claim** A refusal attempt is neither an independent opportunity nor a confirmed permanent rejection. Strategy state on the blocker list alone does not identify the cause of a paper refusal.
- **Evidence** Dec 15 19:38 UTC replay had 112 alert first refusals, 17 control first refusals and 58 suppressions. Every alert listed shadow status. Additional first blockers included 37 spreads and 19 stale quotes. No completed return window.
- **Status** open pending review. Offline python -m jarvis.research.opportunity_outcomes DATA_ROOT refreshes the ledger and writes outcome_reports and forward_outcomes in research/opportunities.sqlite3. Use the most recent successful report timestamp. Model next-open-5m-close-v1 starts at the first regular open at least five minutes after the first refusal per study, event and sleeve, or after suppression. Measures through closes 1, 2, 5, 10 and 20 including entry day. Requires every session and matched SPY. Split adjusted with ex-date cash after entry, assumed 10.87 bps per side on both, no financing or account constraints. Worst and best are hypothetical net daily extremes. These overlapping descriptive outcomes are neither factor alpha nor realizable fills. Missing bars stay unresolved. Subsequent fills require separate reconciliation. Run after daily bars finalize. No scheduled job installed.

### F-019 — Bid and ask could inherit a recent trade timestamp

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** jarvis/providers/broker/alpaca_paper.py around 498, scripts/run_paper_catalyst.py at _quote_diagnostic and the final entry review, jarvis/core/market.py at spread_bps
- **Claim** An undated market could appear fresh via the trade timestamp. Fetching the final snapshot before regime refresh and disk work could also consume its freshness budget. Neither explains a known fraction of past refusals.
- **Evidence** The first 112 distinct alert refusals in the local Dec 15 sample included 37 wide spreads (median 525.9 bps, 22 over 500 bps) and 19 stale quotes (median age 31.3 seconds, budget 15). Original logs omitted bid, ask and receipt time. IEX snapshots describe one venue. The midpoint spread formula passed an independent 97.50/102.50 example at 500 bps. The offline adapter test also covers a fresh trade paired with a missing or stale quote timestamp.
- **Status** open pending review. Require independent timestamps, perform slow work before refreshing the quote and preserve the configured limits. New quote_gaps.jsonl observations and the quote field on future refusals separate age at receipt from time spent locally. Compare simultaneous consolidated quotes before generalizing venue spreads. Reconcile concurrent recovery edits before release. Reporting withholds counts for torn signal journals.

### F-020 — Measuring only submissions makes the timing question unanswerable

- **Raised by** Codex
- **Date** 2026-12-15
- **Severity** high
- **Location** jarvis/research/opportunity_outcomes.py, jarvis/research/quote_audit.py, tests/unit/test_quote_audit.py
- **Claim** Under the standard policy 11.9 assumed gross bps cannot reach 15 net bps. Funding research with simulated observations independent of execution avoids changing limits. The registered fill comparison remains blocked.
- **Evidence** The saved ledger contained 113 assignments at the Dec 15 replay. No completed pair. Offline quote audit found no original snapshots for the first 112 alert and 17 control refusals. Do not reconstruct original bids and asks from rounded spreads.
- **Status** open pending review. Run python -m jarvis.research.opportunity_outcomes DATA_ROOT after close with finalized bars. The explicit --saved-study STUDY_ID option labels previously imported coverage when the current paper files disagree. Standard policy is a baseline, not proof of any particular run's overrides. Assignment and scheduled control times map to the next regular open with at least five minutes of lead time. Compare equal session counts through closes, matched by signal and horizon. Mean differences are assignment minus delayed, net and SPY-relative. No intraday barriers, account limits or actual fills. Overlap, missing marks and assigned event selection limit inference. This is exploratory and does not amend or score the registered protocol.
- **Quote audit** Run python -m jarvis.research.quote_audit DATA_ROOT. Timestamped reports under research/quote_audit list first refusals per sleeve and exact windows for needs_sip. The optional local sip.jsonl takes one object per window using its symbol, start and end plus feed "sip", retrieved_at (UTC at least 15 minutes after end), complete true and quotes (array of t, bp, ap values from all pages). No automatic downloads. Only use complete trusted exports. The last quote in the preceding 15 seconds is compared to the recorded IEX book. Wide_only_iex describes the spread threshold alone and cannot establish a fill or remove another blocker.

### F-021 — A crash or timeout could send the same paper order twice

- **Raised by:** claude
- **Date:** 2026-12-15
- **Severity:** critical
- **Location:** `jarvis/execution/order_ledger.py` (reconcile), `jarvis/execution/entry_store.py`, `scripts/run_paper_catalyst.py`
- **Claim:** Four paths could duplicate a send. (1) A RESERVED order with one empty broker lookup became NOT_SENT and could be re-sent. (2) A SQLite PENDING entry orphaned by a crash froze entries forever, with no code to resolve it. (3) A lost reply raised out of the run and skipped the other sleeve's stops. (4) Nothing stopped two runners from running at the same time.
- **Evidence:** Before the fix, `tests/unit/test_order_ledger.py::test_crash_after_reserve_before_send_is_not_sent` asserted the unsafe NOT_SENT. Now `test_reserved_row_is_never_closed_by_one_empty_lookup`, `tests/safety/test_paper_runner_recovery.py::test_a_send_whose_reply_is_lost_is_never_resent`, `test_a_crash_after_reserving_never_resends_within_the_grace_period`, `test_a_second_concurrent_runner_does_nothing` and `test_an_orphaned_entry_reservation_settles_from_the_broker` check what reaches an in-memory Alpaca exchange.
- **Status:** fixed (uncommitted). See `docs/EXECUTION_RELIABILITY_REVIEW.md`.

### F-022 — Exits could sell shares the experiment never bought, and a fired stop could un-fire

- **Raised by:** claude
- **Date:** 2026-12-15
- **Severity:** critical
- **Location:** `scripts/run_paper_catalyst.py` (stop check), `jarvis/execution/order_ledger.py` (`books`)
- **Claim:** Exits sold the whole account position in the symbol. A saved stop applied to any holding of that symbol. An exit that went unfilled was dropped if the price recovered.
- **Evidence:** Covered by `test_partial_fill_exit_sells_only_the_experiments_shares` (6 of 11 shares sold), `test_a_saved_stop_for_a_position_the_experiment_does_not_own_is_dropped`, `test_exit_never_sells_more_than_the_account_releases` and `test_a_triggered_stop_stays_due_after_a_rebound`.
- **Status:** fixed (uncommitted). Ownership now comes from confirmed fills per signal in the append-only order ledger. The stop, target and time stop travel with the entry order.

### F-023 — The paper experiment reported healthy while unable to trade at all

- **Raised by:** claude
- **Date:** 2026-12-15
- **Severity:** high
- **Location:** `scripts/run_paper_catalyst.py`, `jarvis/apex/catalyst_paper.py::entry_feasibility`
- **Claim:** No order was ever reserved. The registered assumed edge of 11.9 bps is below the 15 bps net minimum even at zero cost (audit A15), so the RiskManager refuses every entry. The run still exited 0 and its heartbeat read healthy. Refusal records also named the stage but not the rule that refused.
- **Evidence:** On a copy of the live data, neither sleeve has an `orders.jsonl` or `entry-intents.sqlite3`. Refusals: 2,608 rows in alert (2,252 risk_manager, 356 data_freshness) and 249 rows in control (198 risk_manager, 51 data_freshness). `test_the_shipped_policy_is_reported_infeasible_every_run` checks the new behaviour.
- **Status:** fixed as visibility. Every run now prints `INFEASIBLE: …`, exits 4 and beats unhealthy. Refusals record `risk_reasons`, `failed_stages` and `policy_digest`. The design conflict itself is still open: it is the operator's decision (main's paper-policy overlay, or a re-registered design). No gate was loosened.

### F-024 — One bar file held two securities, and labels spliced them

- **Raised by:** claude (research)
- **Date:** 2026-12-15
- **Severity:** high
- **Location:** `data/historical/daily/BNKU.parquet`, `jarvis/research/swing_panel.py::build_labels`
- **Claim:** BMO called the BNKU ETN (settlement 2024-07-25). A different note took the ticker from 2025-02-20. The local file holds both, and positional shifts labelled BNKU's June–July 2024 rows `normal` at −30% to −59%. The same hole/splice pattern occurs across the universe: in the 10-year panel, 6,642 gaps in 663 symbols, 4,830 twenty-day labels crossing a gap, and 96 suspected identity changes.
- **Evidence:** the BMO notice (2024-07-08), EODHD `BNKU_old` (ISIN US0636798235, last real trade 2024-07-24 at 36.13). `scripts/audit_bar_integrity.py` output under `data/research/bar_integrity/`. Tests in `tests/unit/test_bar_integrity.py`.
- **Status:** guarded, not rebuilt. `build_labels(sessions=)` marks gap-crossing labels `gap` with no return. The swing book ends registered securities on their last trade (`jarvis/research/security_events.json`). Saved panels are unchanged. Vendor-missing days were not backfilled, because that writes the shared bar store.

### F-025 — The panel's 30% delisting recovery turns takeovers into −70% losses

- **Raised by:** claude (research)
- **Date:** 2026-12-15
- **Severity:** medium
- **Location:** `jarvis/research/swing_panel.py` (`PanelConfig.delisting_recovery = 0.30`)
- **Claim:** In a liquid universe most names that stop trading are cash takeovers. 3,238 twenty-day `delisted` labels (173 symbols) average −70.0% under the convention and −0.08% at their last traded price. Separately, vendor zero-volume placeholders (NWLI, DCPH, EVBG, IBTX, TWOUQ and others) keep delisted names "listed" to the data end.
- **Evidence:** 10-year panel recomputation in `docs/RESEARCH_RELIABILITY_REVIEW.md` §2.
- **Status:** open for the panels (they need a rebuild with per-event terminal values). The swing book treats terminal recovery as an explicit reported bound and removes placeholder rows. Universe-relative statistics in ledger 21–43 need re-measurement before reuse.

### F-026 — Verification of Codex's swing book and factor model (F-015), with three repairs

- **Raised by:** claude (research)
- **Date:** 2026-12-15
- **Severity:** high
- **Location:** `jarvis/research/swing_book.py`, `jarvis/research/factor_model.py`, `scripts/attribute_swing_trend.py`, `scripts/neutralised_swing_test.py`
- **Claim:** The core mechanics are correct: next-open entry, h funded sleeves, fixed shares, dividends in adjusted units, self-financing, holdings priced after leaving the universe. The factor model's RF and schema handling is also correct. Three defects remained:
  1. any hole stopped the study (BNKU, then ASBP);
  2. placeholder rows counted as trades;
  3. ticker reuse was not handled.
  Separately, the 2.4-year panel also used the split-biased universe (72,250 rows, 3.8%; audit A72), and same-sleeve cohorts overlap 80%, so costs are overstated.
- **Evidence:** `tests/unit/test_bar_integrity.py` (hand-valued stale, delayed-exit, terminal and reuse cases). Codex's tests in `tests/unit/test_swing_book.py` still pass. The rerun of `above_ma_300_frac`, top 10%, 20 sessions gives net six-factor alpha of −5.33%/yr (t −1.63) at full recovery, −6.32% at 30% recovery, −4.22% on the rebuilt universe, and −2.64% gross at zero cost (t −0.81). All four neutralised variants are between −3.5% and −5.3%.
- **Status:** fixed (uncommitted at time of writing). An explicit `GapPolicy` (default strict), a terminal-event registry, placeholder removal, `--universe rebuilt`, and a printed zero-cost bound. No edge in any variant. Exploratory only.

### F-027 — Deflated Sharpe treated dependent rows as independent evidence (audit A96)

- **Raised by:** claude (research)
- **Date:** 2026-12-15
- **Severity:** medium
- **Location:** `jarvis/research/validation.py::deflated_sharpe_ratio`
- **Claim:** Using the raw row count let repetition alone move the probability from 0.21 to 0.9999.
- **Evidence:** `tests/unit/test_validation.py::test_deflated_sharpe_does_not_count_repeated_outcomes_as_evidence`.
- **Status:** fixed (uncommitted at time of writing). Uses the effective sample size, or a stated `effective_n`. The repeated case now gives 0.40. A113, A123 and A93 remain open.

### F-028 — Verified share-class mismatches still ranked on inflated ratios

- **Raised by:** claude (research)
- **Date:** 2026-12-15
- **Severity:** medium
- **Location:** `jarvis/apex/conviction.py::score`, `jarvis/apex/scan.py::score_row`, `jarvis/apex/sharecount.py`
- **Claim:** The share-count audit runs only on the surfaced shortlist after ranking, and it notes rather than corrects. IBKR (0.258), EE (0.293) and KNTK (0.441) therefore ranked on E/P, OCF/P and B/M inflated 2.3–3.9x.
- **Evidence:** the 2026-09-19 measurement in the `sharecount.py` docstring. `tests/unit/test_share_class_guard.py`.
- **Status:** fixed for verified names (uncommitted at time of writing). The dated list `jarvis/apex/share_class.json` makes the scorer drop those ratios before ranking. Names not on the list are unverified, not verified-clean. HG is not added because it has no measurement.
