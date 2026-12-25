# SWING ALPHA REFOCUS

Mission change recorded 2026-09-02. JARVIS becomes an autonomous, regime-aware
**swing** trading system for liquid US equities and ETFs, holding 2–20 days,
using intraday data for timing rather than for holding.

Nothing is rewritten. This records what already serves the new mission, what
changes, what is set aside, and — most importantly — which assumptions in the
new mission conflict with what the providers actually deliver.

---

## 1. Current state, measured not remembered

1,058 tests passing. 47 modules, ~19,000 lines. Git history intact.

| Layer | Modules | State against the new mission |
|---|---|---|
| `core` | 11 | IMPLEMENTED. Clock, provenance, gates, signals, strategy lifecycle. |
| `providers` | 7 | IMPLEMENTED. Six data clients plus Robinhood OAuth/MCP. |
| `storage` | 4 | IMPLEMENTED. Bars, universe, options, event archive. |
| `research` | 19 | IMPLEMENTED. Backtest, momentum, fundamentals, price action, factor model, literature, hypothesis registry. |
| `statistics` | 7 | IMPLEMENTED. Bootstrap, HAC, multiple testing, permutation, calibration, conformal, regime-conditional. |
| `risk` | 3 | IMPLEMENTED. Policy, breakers, RiskManager with unconditional veto. |
| `decision` | 2 | IMPLEMENTED as a deterministic assurance framework, not a second deployed LLM. |
| `execution` | 3 | IMPLEMENTED. Reconciliation, decision/submission engines, shortfall. |
| `portfolio` | 1 | IMPLEMENTED. Shrinkage, ERC, HRP, min-variance. Not wired to live sizing. |
| `scheduler` | 1 | IMPLEMENTED, single-clock. Cannot trade by construction. |
| `intelligence` | 1 | PARTIAL. Deterministic regime classifier, not live-wired, no strategy permissions. |
| `dashboard` | 0 | **NOT IMPLEMENTED.** The refocus brief lists it as existing; it is an empty package. |
| `alerting` | 0 | NOT IMPLEMENTED. |

Research standing: **20 ledger entries, 17 rejections, 0 adoptions.**
Hypothesis registry: 8 tested, family-wise alpha now 0.00625.
Literature registry: 9 families, one at TIER_2, nothing above it.
**No strategy has ever been approved. Autonomy off, capital limit $0.**

---

## 2. KEEP — serves the new mission unchanged

Everything below already does what the swing mission needs.

- **All six providers + Robinhood MCP.** Broker read, reconciliation, OAuth,
  write-blocking verified.
- **The entire statistics package.** Purged/embargoed CV, dependent bootstrap,
  effective sample size, DSR, PBO, Reality Check, SPA, Holm/BH, placebo,
  calibration, conformal, regime-conditional. Section 14 asks for exactly this
  and it exists.
- **RiskManager, risk policy, circuit breakers.** Unconditional veto, no
  override parameter, operator-only loosening.
- **Execution engine.** Gate ledger, record-before-send with
  `SubmissionOutcomeUnknown`, shadow default, injected submitter.
- **Factor attribution.** FF5 + momentum with HAC errors. This is what
  separates alpha from beta, which section 1 makes the central objective.
- **Implementation shortfall.** Measured 10.87bps mean market-order cost against
  the 5bps previously assumed.
- **Event archive.** Point-in-time by retrieval time, section 15's honesty
  requirement already enforced.
- **Portfolio construction.** Shrinkage covariance, ERC, HRP — section 13's
  correlation-cluster requirement.
- **Hypothesis + literature + research ledgers.** Pre-registration, trial
  counting, evidence tiers.
- **Scheduler.** Holds only a DecisionEngine; three tests assert it can never
  submit.
- **Backtester.** Next-open fills, participation caps, delisting handling with
  configurable recovery.
- **Claude/Codex loop.** `AGENTS.md` + `.ai/reviews/`. Already produced two
  confirmed fixes.

---

## 3. MODIFY — exists but needs work for swing

| Component | Change required |
|---|---|
| `intelligence/regime.py` | Add strategy permissions and a gross-risk multiplier (§9). Today it emits a label only. Wire it into the funnel. |
| `scheduler/loop.py` | Add the second clock. Today it is one interval-driven loop; §3 needs a 15m/30m/EOD/overnight cadence plus an event-triggered path. |
| `research/price_action.py` | Extend to the §8 feature set: the 20/50/100/150/200/300 DMA family with slope, persistence and ATR-normalised distance. Currently pattern-focused. |
| `storage/bars.py` | Add rolling-state feature updates. §19 is explicit: do not recompute 300-day averages from scratch every 15 minutes. |
| `execution/engine.py` | Add post-submission stages — reconciliation, fill confirmation, exit-plan attachment, journal. Codex F1 flagged the tail of the pipeline as absent. |
| `core/events.py` | Already carries the MarketEvent schema §6 asks for. Needs the classification and materiality pipeline on top. |
| `portfolio/construction.py` | Wire to live sizing; add sector and event-concentration constraints once sector data exists. |

---

## 4. DEPRIORITIZE — real work, wrong wave

- **Options research.** Data is verified available (2.9M bars, 88 expiries back
  to 2018) but has no historical bid/ask, open interest or IV, and RiskManager
  models no assignment or collateral. §12's data gate cannot pass. Park it.
- **Pairs / statistical arbitrage.** Needs a short leg the account cannot hold.
  Already RESEARCH_ONLY.
- **Inverse-ETF and midterm seasonality.** Measured and rejected: the seasonal
  effect is real (p=0.0049) but the average midterm year is positive and inverse
  decay is 0.10–0.17%/month.
- **Alerting and dashboard.** Dashboard needs Node, which is not installed.
  Neither blocks research.
- **Short-term reversal.** Its hurdle is several round trips a month against a
  measured 21.6bps round trip.

---

## 5. CONFLICTS between the brief and measured reality

These are the parts of the refocus that cannot be built as written.

### 5.1 Government contracts are not a live event source — HIGH

§5 assumes USAspending.gov can trigger trades. Queried live: it returns
**cumulative contract vehicles, not discrete new awards**. The largest recent
records are Battelle (start date 1978), UT-Battelle (1999), Sandia (2017) —
decades-old master contracts whose "last modified" date is an accounting update.
Median age of returned awards: **7,056 days**. Recipients are national
laboratories and LLCs that do not map to tickers.

USAspending is a **settlement and accounting database**, not a news feed. The
tradeable moment — a company announcing a win — reaches the market by press
release and by the DoD's daily 5pm contract announcements, well before
USAspending reflects it.

**Consequence:** contract events are viable for *building a research dataset*,
not for live triggers, unless a genuinely low-latency source is found and
verified. SAM.gov and defense.gov daily announcements are the candidates and are
**unverified**. §5's own instruction — do not assume "contract = buy" — stands,
and the latency problem is prior to it.

### 5.2 Intraday history cannot support intraday backtesting — HIGH

§3 and §8 want intraday entry timing. Measured: Tiingo IEX gives roughly
**6 months at 5-minute** and **13 months hourly**, IEX-only, a fraction of
consolidated volume.

**Consequence:** intraday timing can be used **live** and validated **forward in
shadow**, but it cannot be backtested over years. Any claim that intraday entry
timing adds value must come from shadow evidence, not history.

### 5.3 Sector data is not entitled — MEDIUM, blocking

§7, §9, §10 and §13 all need sector membership: sector leadership,
sector-relative strength, sector concentration limits. Tiingo's metadata returns
the field names but the values are the literal string
`"Field not available for free/evaluation"` — 3,621 UNKNOWN and 1,178
placeholder across 4,807 symbols. `risk_policy.yaml` has carried
`max_sector_pct: 0.35` since the first commit with nothing behind it.

**Free fix:** SEC EDGAR `submissions` carries `sic` and `sicDescription` per
filer and pairs with the CIK map already cached. This is Wave 1 work, not
optional.

### 5.4 Event history is zero days — acknowledged by §15

Archive holds 1,876 items but **0 days of point-in-time depth**, because
everything predating collection is backfilled. §16's live event gate is
correct; §15's `SHADOW_DATA_COLLECTION` status is the honest state.

### 5.5 The dashboard does not exist

§20 refocuses it and §21 says preserve it. It is an empty package.

### 5.6 PDT stops being a constraint — this one is good news

The 2–20 day horizon means positions cross overnight, so they are not day
trades and the 3-per-5-days limit never binds. The previous mission's intraday
ambitions were structurally untradeable at $1,500; **this one is not.**

---

## 6. New architecture — the delta only

The existing spine is unchanged. Three additions:

```
  DATA + EVENTS
       |
  +----+--------------------+
  |                         |
SCHEDULED (15m/30m/EOD)   EVENT ENGINE      <- NEW second clock
  |                         |
  +----+--------------------+
       v
  FEATURE ENGINE (rolling state)            <- MODIFY, incremental
       v
  REGIME ENGINE (+ permissions)             <- MODIFY, emits multipliers
       v
  SWING SCANNER (quant funnel)              <- NEW
       v
  ML RANKING -> EXPECTED RETURN/RISK        <- EXISTS, retarget to 2-20d
       v
  PORTFOLIO ENGINE                          <- EXISTS, wire up
       v
  DECISION ASSURANCE -> RISKMANAGER         <- EXISTS
       v
  EXECUTION -> ROBINHOOD                    <- EXISTS
       v
  POSITION MONITOR -> EXIT ENGINE           <- NEW
       v
  ATTRIBUTION / JOURNAL -> RESEARCH         <- PARTIAL
```

---

## 7. Migration plan — smallest safe path

**Wave 1 — COMPLETE.** Each step landed with tests and a commit.

| # | Step | State | What it produced |
|---|---|---|---|
| 1 | SIC sector data from SEC | DONE | 1,130/1,500 classified (75.3%). `max_sector_pct` enforceable for the first time. |
| 2 | Liquid universe + snapshots | DONE | ~570–664 names/quarter, 12–16% churn, point-in-time. |
| 3 | Regime permissions | DONE | Family permissions + gross multiplier, every mapping stamped `PRIOR`. |
| 4 | Swing feature engine | DONE | DMA family, ATR-normalised, incremental path proven equal to batch. |
| 5 | Labelled panel | DONE | 2/3/5/10/15/20d forward returns; delisting distinguished from data end. |
| 6 | Second clock | DONE | `Every` / `BeforeClose` / `AfterClose` / `OnEvent`, early closes honoured. |
| 7 | Position monitor | DONE | Exit decisions; stale quote may neither fabricate nor suppress an exit. |

Six bugs were caught by the tests written alongside, and each is recorded in its
commit message rather than quietly fixed:

- SIC range shadowing put every film studio in Consumer Discretionary.
- Corwin-Schultz as published has a 74.5bps floor at a true spread of zero.
- The overnight-gap bias runs *downward*, the opposite of what the first
  docstring claimed — a gapping name reads tighter than it is.
- Wilder's ATR seed differs from `ewm(adjust=False)`, so the incremental and
  batch feature paths disagreed at 225 of 600 bars.
- The overnight scheduler job, wired with the default `market_hours_only=True`,
  would have been skipped on every tick and never run once.
- A safety test grepping source text for `ExecutionEngine` fired on a docstring
  saying there is no `ExecutionEngine` — the second over-broad test of that
  shape in this project.

**A larger finding, not on the original list.** Building the first real
snapshots showed JNJ, XOM, WMT, PG, CVX and PFE were absent from the liquid
universe — not rejected, absent. The bar store was built by a systematic
alphabetical sample, which is right for unbiased research and wrong for a
tradeable universe, because a screen can only reject what it can see. 22,201
listed names had no bars. `scripts/backfill_bars.py` is fetching them; until it
finishes, every universe figure above is a floor rather than the final number.

**Wave 2 — items 1, 2 and 4 are now DONE**, and all three came back negative
or neutral, which is the useful outcome to have measured.

1. ~~Wire the position monitor into the scheduler.~~ Done, on the fast clock,
   with `ExitPlanStore` behind it.
2. ~~First swing research pass.~~ Done. Rejected: the slow-trend family is
   momentum with leverage. Two further literature families (52-week high,
   idiosyncratic volatility) also rejected.
3. Sector-relative and benchmark-relative strength — still open. Sector data
   now exists and covers funds by mandate as well as companies by SIC.
4. ~~Regime mapping validation.~~ Attempted and failed: trend conditioning finds
   nothing (placebo p=0.947), volatility conditioning produces a tempting
   monotonic ordering that survives neither Holm correction nor the placebo.
   Every permission entry stays `PRIOR`.

**What is left that could actually change the answer**, in order:

1. Re-run the research on the full universe once `backfill_bars.py` completes.
   More cross-sectional breadth is more power, not a different method.
2. Sector-relative strength (item 3 above), the one untested price-derived idea
   that is not a restatement of momentum.
3. Events — gated on the archive reaching 365 days of point-in-time depth. A
   calendar constraint; the collector runs, so the clock is ticking.
4. Options — gated on `RiskManager` modelling assignment, collateral and expiry,
   and separately on there being no historical bid/ask to backtest against.

The honest summary after Wave 1 and most of Wave 2: **the price-derived search
space is close to exhausted on this data, and the machinery that says so has
been controlled in both directions.** Seven families tested, seven rejected, and
a leaked-label control confirms the pipeline would have found an edge of 19.3bps
per five days — below the 21.6bps it costs to trade.

Event-driven execution stays Wave 3, gated on the event archive reaching 365
days, which is a calendar constraint no amount of building removes.

**No live autonomy is enabled by this refocus.** Autonomy stays false, capital
limit stays $0, no strategy is promoted.

Event-driven execution is Wave 3 and is gated on the event archive reaching
365 days, which is a calendar constraint no amount of building removes.

**No live autonomy is enabled by this refocus.** Autonomy stays false, capital
limit stays $0, no strategy is promoted.

---

## 8. Data gaps, ranked

| Gap | Impact | Fix | Wave |
|---|---|---|---|
| Sector/industry membership | Blocks 4 sections | SEC SIC codes | 1 |
| Point-in-time event history | Blocks event strategies | Calendar. Keep collecting. | 3 |
| Low-latency contract source | Blocks §5 as written | Verify defense.gov / SAM.gov | 2 |
| Intraday depth | Limits timing research | Shadow-forward only | 2 |
| Historical option quotes | Blocks §12 gate | None available | Future |
| PIT identity mapping | Survivorship risk | Ticker-change history | 2 |
