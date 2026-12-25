# Paper timing experiment: does entering soon after a catalyst alert pay?

Status: **REGISTERED 2026-12-13 as H-e993e7f5df** (PRE_REGISTERED, family
`catalyst_entry_timing`, trial 27 in `hypothesis_registry.jsonl`). The operator chose
conviction sizing and registration before the wide-universe signal rate was
measured. None of the rules below may change now; a changed rule is a new
hypothesis, and the evidence bar at registration was a family-wise alpha of 0.00185. `scripts/run_paper_catalyst.py --execute` refuses to run
without a PRE_REGISTERED hypothesis id from the `catalyst_entry_timing` family.

Drafted 2026-12-13 on the desktop, branch `paper/alpaca-adapter`. The rules are
code in `jarvis/apex/catalyst_paper.py` (`CatalystPolicy`), tested in
`tests/unit/test_catalyst_paper.py`; where this text and the code disagree, the
code is what ran.

## Question

When `catalyst_watch` (every 600 s) flags a **positive, high- or
medium-materiality** event for a name, does entering in that same session earn
more, net of costs, than entering the same name at a random time in the next
two sessions?

That is a question about **entry timing** only. Holds are 5 sessions, inside
CLAUDE.md's 2–20 day swing horizon. This is not intraday trading.

What "the alert" means matters. Most qualifying rows reach `catalyst_watch` 1–6
hours after publication (26 of 38 rows, 2026-11-29 to 12-13). So this tests
"enter when JARVIS notices" against "enter later", not "enter the moment the
news breaks".

## What high and medium mean

Materiality comes from deterministic keyword and filing-item rules in
`jarvis/research/context.py`; no language model is involved.

- **High:** headlines about M&A (acquire, merger, takeover, buyout, tender
  offer), guidance or outlook, earnings results, legal or regulatory action, or
  a CEO/CFO change; and 8-K items such as 1.01/1.02 (material agreements), 2.01
  (acquisition completed), 2.02 (results), 2.05, 5.01, 5.02, plus the red-flag
  items 1.03, 2.06, 3.01, 4.01, 4.02.
- **Medium:** buybacks, dividends and offerings; analyst upgrades, downgrades
  and price targets; contracts, partnerships, launches, FDA approvals; and
  10-Q/10-K filings.
- **Positive** means the headline contains a positive word (beat, raise,
  upgrade, record, surge, jump, soar, approve, win, boost, top) and no negative
  one. Filings carry no direction, so in practice every signal here is a news
  headline.

## Design: two Alpaca paper accounts, one signal stream

| | Sleeve `alert` | Sleeve `control` |
|---|---|---|
| Account | Alpaca paper #1 (`ALPACA_PAPER_API_*`), $10,000 | Alpaca paper #2 (`ALPACA_PAPER_CONTROL_API_*`), $10,000 |
| Signals | identical | identical |
| Entry window | the alert's session, from first sight to 30 min before the close | one 10-minute slot, uniform over the next 2 sessions, to that session's last slot |
| Size | conviction-sized share count, fixed once per signal | the same share count |
| Stop and target | one absolute price each, fixed once from the live price at the first in-session cycle after the alert | the same prices |
| Time stop | last slot of the 5th session after the alert session | the same timestamp |

The control slot is drawn from a SHA-256 hash of the event id and a fixed salt,
at intake, and appended to `signals.jsonl` before either sleeve acts. It cannot
be redrawn after the price moves, and anyone can recompute it.

Because the sleeves differ only in entry time, the paired difference per signal
estimates the value of timing. The control is the placebo: if the random entry
does as well, the alert timing has shown nothing.

If the price is at or below the shared stop (or at or above the shared target)
when a sleeve's window opens, that sleeve stays in cash, as a delayed entry with
the same stop would have. The pair still counts, with that sleeve's return zero.

Every order, in both sleeves, goes through `DecisionEngine`, `RiskManager` and
`ExecutionEngine` in PAPER mode, which submits only to a verified
`AlpacaPaperBroker`, which talks only to Alpaca's paper host. No language model
is on the order path. The runner is its own scheduled task, never inside
`run_scheduler.py` (safety invariant 5; a test checks this).

## Signal rule (fixed before the first trade)

- Source: `data/live/catalysts.jsonl`, rows with `materiality` in {high, medium}
  and `direction == "positive"`, first seen at or after the experiment start.
- Dropped as old news: rows first seen more than **24 hours** after their
  publication time, and rows with no publication time. In the 2026-11-29 to
  12-13 log, 7 of 38 qualifying rows were more than 24 h late.
- No stop from stale data: a name whose stored daily bars miss more than 3
  completed sessions gets no shared stop. Its signal waits, and is logged as
  skipped if its window closes first (safety invariant 10). On 2026-12-13 every
  name that has carried a signal had bars through 2026-12-10, but the
  2026-12-13 desktop audit found 1,379 universe names ending 2026-09-17.
- One active signal per symbol: while an earlier signal for the name is pending
  or held in **either** sleeve, later events for it are suppressed (and logged
  as such), so both sleeves always face the same signals.
- Long-only, whole shares, limit orders at the quote plus a 0.2% collar,
  regular session only. An unfilled entry is cancelled after 10 minutes and
  retried while its window is open.
- Size (operator decision 2026-12-13): conviction sizing, identical in both
  sleeves. When a signal's stop is set, its share count is fixed once:
  `floor(min(base x 1% x (0.5 + conviction) / (price - stop), base x 15% / price))`,
  where base is the smaller account at the start ($10,000), fixed. Conviction is
  deterministic: 0.4 x event type (earnings surprise 1, high 2/3, medium 1/3) +
  0.3 x corroboration (distinct sources from 24h before the first sighting to
  sizing: 1->0, 2->0.5, 3+->1) + 0.3 x APEX ((composite - 0.5)/0.25, clipped).
  A missing or >3-day-old APEX score is left out and the weights renormalised.
  So each trade risks $50-$150 at its stop. Zero whole shares is a refusal,
  logged. The RiskManager may cut the count (sector 35%, industry 25%,
  correlation cluster 40%), never raise it; a cut can differ between sleeves.
- Everything else is the RiskManager's: hard limits in `config/risk_policy.yaml`
  (max 15% per position, 8 open positions, 95% gross), liquidity and spread
  gates, earnings blackout, circuit breakers.

## Universe (changed 2026-12-13, before registration)

The first draft drew signals from `catalyst_watch`'s watchlist, which was 9
stocks. That was a defect, not a design: a screen that sees 9 names can only
ever trade those 9. `catalyst_watch` now also runs a market-wide pass
(`jarvis/research/market_feeds.py`) over the whole liquid universe (3,590
names in the 2026-06-30 snapshot):

- every 8-K from EDGAR's current-filings feed, with item codes;
- Massive, Alpaca/Benzinga, Finnhub and EODHD news;
- earnings results from Finnhub's calendar, with a direction taken from the
  numbers: EPS at least 2% beyond the estimate AND revenue on the same side of
  its estimate. Mixed results stay unknown.

The paper runner trades only names in the newest liquid-universe snapshot.
The first live wide pass (2026-12-13, about two days of backlog) took 18
seconds and logged 1,951 events on 510 names; 12 were positive high/medium.
The signal rate below was measured BEFORE the wide pass and understates it.
Measure a full week of the wide pass before registering.

## How many signals to expect (measured on the old 9-name watchlist)

From `data/live/catalysts.jsonl`, 2026-11-29 to 2026-12-13 (measured
2026-12-13): 3,768 rows; 115 high and 163 medium materiality; 38 of those are
positive (16 high, 22 medium), on 24 symbol-days but only **9 distinct
symbols**, because `catalyst_watch` watches a short list (holdings, the latest
pipeline book, `data/live/watchlist.json`), not the market.

Replaying that log through the rules above gives **9 signals in about 10
sessions** (VST twice; GOOG, NVDA, COP, MU, JKHY, HST, ALL once). At about one
signal a session, **100 pairs take about 5 months**. The evaluation is at 100
pairs or 6 months, whichever comes first.

The fastest lever is a wider watchlist. It changes the universe, so it is a
different hypothesis, and has to be decided **before** registration, not
during.

## Measurements and success criteria

- **Primary metric:** per-signal paired difference in return,
  `r_alert − r_control`, each from fill to exit, net of the spread at fill and
  the repo's cost model. Paper fills are idealised (no queue, no market impact),
  so the cost model is charged on top.
- **Sample:** at least 100 paired signals. Report raw N and effective N
  (overlapping holds are not independent).
- **Success:** mean paired difference > 0 with a 95% moving-block bootstrap
  interval that excludes zero, after the multiple-testing correction that
  `HypothesisRegistry.required_evidence` sets for the registry's trial count.
  The sign must agree in both halves of the sample. Report effect size and
  interval beside any p-value.
- **Evaluation:** once, at 100 paired signals or 6 months, whichever is first.
  There is no early stop based on peeking. Risk breakers and the kill switch can
  stop trading at any time.
- **Failure is a result.** A null or negative result goes in
  `research_ledger.jsonl` like any other.

## What this cannot show

- Paper fills are kinder than real ones; a paper edge smaller than the real
  spread is no edge.
- Quotes come from Alpaca's free IEX feed, which is a thin slice of volume.
  After hours on 2026-12-11 it showed SPY at 688.90 / 731.16. Spreads must be
  checked in the first market-hours plan-only run. The paid SIP feed would be
  the operator's purchase decision.
- Size does not transfer. The real account is far smaller. At $10,000 a trade risks $50-$150 at its stop.
  At the real size, whole shares rule out most names above ~$100. See
  `jarvis/apex/feasibility.py`.
- Nine symbols, one regime, a few months. A positive result earns a longer
  shadow record, not capital.

## Operator steps before the first paper order

1. ~~Two Alpaca paper accounts with keys in `.env`~~. Done 2026-12-13: two
   distinct paper accounts verified read-only, $10,000 each, no positions.
2. Optional, in each paper account's settings: turn shorting off and set margin
   to 1x. The code already refuses shorts and treats cash as buying power.
3. Decide the watchlist (see above), then approve this pre-registration; the
   registration script is run after that.
4. Watch one plan-only run in market hours (spreads, sizes, refusals).
5. Approve the scheduled task for `scripts/run_paper_catalyst.py --execute
   --hypothesis H-...`, every 10 minutes in regular hours. Approved
   2026-12-13 for H-e993e7f5df. Creating it was refused by the agent's
   permission check, so the operator creates it. In PowerShell, as the
   operator (this PC is on Eastern time):

   ```powershell
   $py = 'C:\Users\you\jarvis\.venv\Scripts\python.exe'
   $arg = '/c ""' + $py + '" scripts\run_paper_catalyst.py --execute --hypothesis H-e993e7f5df >> "C:\Users\you\jarvis\data\paper\catalyst_runner.log" 2>&1"'
   $action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument $arg -WorkingDirectory 'C:\Users\you\jarvis'
   $w = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At '09:30'
   $r = New-ScheduledTaskTrigger -Once -At '09:30' -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Hours 6 -Minutes 31)
   $w.Repetition = $r.Repetition
   $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
   $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 9) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
   Register-ScheduledTask -TaskName 'JARVIS paper catalyst' -Action $action -Trigger $w -Principal $principal -Settings $settings
   ```

   The experiment's clock starts at the first `--execute` run.

## Paper-only edge minimum (added 2026-12-15)

The first execute day (2026-12-14) produced 30 signals and no orders. The
drawdown breaker refused them first, but the RiskManager would have refused
every one anyway: the experiment assumes about 11.9 bps of gross edge per
trade (`CatalystPolicy.assumed_edge_bps`), and the hard policy requires 15 bps
net of round-trip costs. The design could not trade as registered.

The fix keeps the RiskManager's veto intact (invariant 6) and leaves the
loosening to the operator (invariant 7). `load_paper_policy()` in
`jarvis/risk/policy.py` reads `config/risk_policy_paper.yaml`, a file only the
operator writes, and lets it change one field, `per_trade.min_expected_edge_bps`.
Every other limit, breaker and stop rule comes from `config/risk_policy.yaml`.
Only this runner calls it, and `tests/safety/test_paper_policy.py` keeps it so.
Copy `config/risk_policy_paper.example.yaml` to start.

With the minimum lowered, paper fills measure entry timing only. They are not
evidence that the trades clear costs, and the registered success criteria are
unchanged. Fills before this date: none.
