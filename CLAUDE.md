# CLAUDE.md — JARVIS

Read this first in every session. It is the durable contract for how this
project is built and what may never be done to it.

For the one-page picture of the whole system (both the `jarvis/` package and the
`mac/` tools), see [docs/SYSTEM_MAP.md](docs/SYSTEM_MAP.md).

---

## Mission

JARVIS is an autonomous, regime-aware **swing** trading system for liquid US
equities and ETFs, operated like a very small quantitative fund.

**Holding horizon is 2 to 20 days.** Intraday data is used for entry timing,
exit timing, event response and execution quality -- never for holding. This is
not an HFT system, and the swing horizon is what makes it tradeable at all:
positions cross overnight, so they are not day trades, and day-trade limits
never bind (see docs/CAPABILITIES.md for the 2026 rule change, which is REPORTED,
not verified).

The objective is **net factor alpha after costs** -- not benchmark excess. A
return above SPY that disappears against FF5 plus momentum is beta, and
`jarvis/research/factor_model.py` exists to tell the difference. See
`docs/SWING_ALPHA_REFOCUS.md`.

**The objective is repeatable positive NET expectancy and risk-adjusted alpha
after spreads, slippage, transaction costs, execution uncertainty, taxes, data
costs, and realistic market constraints.**

Not trade count. Not activity. Not model sophistication.

Every candidate trade competes against holding cash, keeping an existing
position, buying the benchmark, and every other candidate. **Zero opportunities
in a session is a valid, correct outcome.** No trade is a valid outcome. A
circuit breaker stopping the system is a successful risk-control event. A
rejected strategy is useful research.

---

## Safety invariants — never violate these

These are enforced by tests in `tests/safety/`. If a change makes one fail, the
change is wrong, not the test.

1. `AUTONOMOUS_TRADING_ENABLED=false` is the default and stays false until the
   operator sets it by hand in `.env`.
2. Live trading requires **three** independent authorizations: the master flag,
   a positive `LIVE_CAPITAL_LIMIT_USD`, and a nominated
   `ROBINHOOD_ACCOUNT_NUMBER`. Any one missing → SHADOW mode.
3. An unset capital limit means **zero**, never unlimited. JARVIS may never
   deploy more than `LIVE_CAPITAL_LIMIT_USD` regardless of broker buying power.
4. **An LLM response may never become an executable order.** Language models
   classify news, extract events, generate hypotheses, and write summaries.
   Orders come only from deterministic Python strategy logic through
   deterministic risk controls.
5. The scheduler may **never** call order placement. Only the Execution Engine
   may, and only after `GateLedger.assert_ready_for_submission()` passes.
6. `RiskManager` has unconditional veto. There is no `force`, `override`, or
   `bypass` parameter anywhere, and none may be added.
7. Hard limits in `config/risk_policy.yaml` may only be **tightened** at
   runtime. Raising one requires the operator editing the file. Not a strategy,
   not a model, not an LLM.
8. Stops may only ratchet in the protective direction. Never widen a stop
   because a trade is losing. No martingale, no revenge trading, no averaging
   down without an independently validated rule.
9. Only `APPROVED_LIVE` strategies with allocated capital may send real orders.
   JARVIS may **pause** a strategy autonomously; only a human may promote one.
10. Stale decision-critical data raises `StaleDataError` rather than being used.
11. Secrets never appear in source, logs, exceptions, docs, or git.
12. Tests never place a real trade. `tests/conftest.py` blocks sockets suite-wide.

---

## Broker reality (verified 2026-09-01 — see `docs/ROBINHOOD_CAPABILITIES.md`)

These are constraints, not preferences:

- **Only account ••••0002 ("Agentic") is tradable.** The other two are read-only.
- **Long-only.** Short selling is unavailable to agentic accounts.
- **No crypto or futures** via MCP.
- **Options ARE available** (verified 2026-09-02; the original sweep was wrong).
  `option_level_2`, 1–4 legs, limit-only for multi-leg. Fee is $0.04/contract
  and irrelevant; the spread is ~1.9% round trip and is the real cost.
  `jarvis/risk/options.py` now models the option envelope as hard constraints —
  assignment, collateral, expiry, pin risk — so the earlier note here that
  "RiskManager models no option risk at all" is out of date. What has not
  changed: `broker.allow_options` in `risk_policy.yaml` is false, enabling it is
  an operator edit rather than a feature flag, and **the operator does not trade
  options and does not intend to.** Option data is read as an equity input —
  implied volatility, skew, term structure — and never to place an order.
- **Fractional positions cannot carry broker-side stops** (fractional requires a
  market order; a stop is not one) → round down to whole shares when a stop is
  required.
- **Stops are regular-hours only.** Overnight gap risk is structurally
  unhedgeable. Size accordingly.
- **No trailing-stop primitive.** Synthesise via ratchet-only replace.
- **Day-trade rules: unverified.** FINRA's PDT replacement is REPORTED effective
  2026-06-04 (transition to 2027-10-20); what Robinhood enforces on ••••0002 is not
  verified. Irrelevant to a 2-20 day swing system. See docs/CAPABILITIES.md.
- **Accounts.** One read-only account (••••0001) and one agent-tradable account (••••0002);
  numbers here are placeholders. Agents place no orders on either account unless authorized.
- **Small accounts.** The live value is computed by
  `jarvis/apex/feasibility.py`. Whole shares are required
  for stops, so most stocks above ~$100 cannot be held at normal weights; see
  jarvis/apex/feasibility.py and the Paper page's "At your real size" card.
- Real money and **pre-existing agentic stop orders** may be present in any
  account. Always reconcile; never clobber orders JARVIS did not place.

---

## Data stack

| Provider | Cost | Role |
|---|---|---|
| **Tiingo (free tier)** | **FREE** — the operator cancelled the paid Power plan; the free tier still answers (2026-12-10 health check) and stays in use as extra data | Historical prices, ETF/benchmark history, news. Free-tier limits are far below Power's: the 150,000/day budget in `providers/quota.py` is stale and the real limits are UNVERIFIED, so expect rate limits and do not plan large backfills on it. |
| **EODHD (EOD Historical)** | **PAID** | Survivorship-complete daily history including delisted names, splits, dividends (`providers/market/eodhd.py`). Close is raw but volume is split-adjusted; `999999.9999` is a placeholder, never a price; old listings of reused tickers are stored as `XXX_old`. |
| FRED / ALFRED | free | Macro, regime inputs, point-in-time vintages |
| Finnhub | free tier | Secondary news, corroboration |
| Marketaux | free tier (small daily quota) | Supplemental global news |
| Alpha Vantage | free tier (25/day, 5/min) | News with ticker sentiment, earnings estimates, an extra cross-check |
| FMP, Twelve Data, Massive (Polygon), Alpaca | free tiers, per-provider budgets (`providers/free_stack.py`) | Daily-bar fallbacks, movers, statements, news, IEX/SIP bars |
| yfinance | free, unofficial scrape, no SLA | The Mac tools' default price and fundamentals source, and an extra cross-check everywhere |
| SEC EDGAR | free (User-Agent required) | Primary-source filings — authoritative |
| GDELT | free | Geopolitical event radar (slow: 20–35s, flaky) |
| Damodaran (NYU Stern) | free | US equity risk premium and industry betas for the DCF (`providers/damodaran.py`) |
| JKP factors | free, CC BY-NC 4.0 | 13 factor themes, daily, for alpha attribution (`providers/jkp.py`, `jkp_factor_set`) |
| Robinhood MCP | free | Broker; authoritative for account, quotes at execution, tradability |

**Use every source that is available (operator decision, 2026-12-10).** More
independent sources mean more cross-checks, so Tiingo (free tier), EODHD, yfinance, Alpha
Vantage and the whole free stack are all in use, on the Mac and on the desktop.
The rules for using many sources at once do not change:

- Where two sources disagree, report the disagreement (as `jarvis fundamentals`
  does). Never silently pick one or average them.
- Every number carries its source and as-of date. yfinance and other unofficial
  feeds are never the sole source of a figure that is quoted, backtested or
  sized on.
- Point-in-time rules apply to every source: fundamentals are gated on `filed`,
  and a current or revised estimate is look-ahead inside a backtest.
- The currency guard in `jarvis/apex/filers.py` applies to every fundamentals
  source.

**Spending.** The one approved paid provider is EODHD (Tiingo's paid plan was cancelled). A further
purchase is the operator's decision and needs `docs/FUTURE_DATA_GAPS.md` to show
which strategy needs it, why the current sources are inadequate, and whether it
is backtestable point-in-time. Quiver and similar stay deferred;
`AlternativeDataProvider` exists as a seam and is implemented by nothing.

Precedence for company-specific claims: **SEC/company filing > independent
reputable reporting > aggregated news feeds.** News sentiment alone is never
alpha. Analyst consensus is never truth. 13F/Form 4 are delayed filings, never
"institutions are buying today".

---

## Architecture — a small investment organisation, not one model

```
DATA                providers, provenance, freshness, quota
QUANT RESEARCH      backtests, statistics, validation, Monte Carlo, ledger
PRIMARY INTELLIGENCE   features, models, ranking, signals, theses
PORTFOLIO CONSTRUCTION sizing, exposure, correlation, hedges
DECISION ASSURANCE  independent review of the above  <-- second AI layer
DETERMINISTIC RISK  RiskManager, unconditional veto
EXECUTION           reconcile, review, submit, confirm, journal
ATTRIBUTION         why it made or lost money
RESEARCH FEEDBACK   back into the ledger
```

Each layer challenges the one before it. The statistical framework challenges
both AI layers. The deterministic RiskManager protects the portfolio when both
are wrong. The research ledger stops us rewriting history afterwards.

Nothing upstream of Execution may place an order.

### Two-stage intelligence

**Primary** answers "what does the evidence suggest we should do?" — classifies
news, extracts events, builds features, ranks securities, produces signals.

**Decision Assurance** (`jarvis/decision/assurance.py`) answers a hostile
question: "is that actually supported, consistent, credible, current,
risk-aware and executable?" It sees the underlying evidence, not just the
conclusion, and recomputes the arithmetic rather than accepting it.

Its authority is deliberately asymmetric:

- It may PASS, PASS_WITH_CAUTION, RECOMPUTE, BLOCK, or escalate to HUMAN_REVIEW.
- It may **never** increase size, raise a limit, clear a breaker, promote a
  strategy, or create a proposal. `apply_to()` cannot return more than it was
  given; a test asserts this for every disposition.
- **An unassessed category counts as a failure**, not a pass.
- **If the reviewer is unavailable, new entries are blocked and exits are
  not.** Increasing risk requires healthy systems; reducing risk does not.

A live autonomous entry requires *all* of: `APPROVED_LIVE` strategy, valid
signal, risk approval, assurance in {PASS, PASS_WITH_CAUTION}, fresh data,
broker review passed, and no active circuit breaker. `may_execute()` enforces
the conjunction.

### APEX: sizing, not searching

`jarvis/apex/` answers a different question from the rest of the project. The
research programme asked whether there is a return edge in this data and, across
20 pre-registered trials, found none. APEX asks how much of each thing to hold
given a conviction ranking and an *explicitly assumed* edge — answerable because
volatility, correlation and drag estimate on far less data than mu does.

Four rules make it honest, and they are not negotiable:

1. **Nothing in APEX estimates an expected return.** Conviction converts to an
   assumed excess return through one visible parameter,
   `SizingPolicy.max_assumed_edge`, and that assumption is printed beside every
   number it touches. No APEX output may be quoted as though it were measured.
2. **Missing evidence is excluded, never imputed.** Below 60% weight coverage
   the scorecard returns UNSCORED. Imputing a neutral 0.5 would launder absence
   into evidence invisibly, because the composite would look complete.
3. **The scorecard is deterministic Python**, per safety invariant 4. An LLM may
   summarise a filing upstream of the inputs; it may not produce the score that
   sizes a position. This is what lets the unattended scan influence anything.
4. **It reports conflicts with `risk_policy.yaml` rather than resolving them.**
   `reconcile_with_hard_policy` never clips the book to fit (which would hide
   the operator's own aggression setting) and never raises a limit (which would
   violate invariant 7).

The `catalyst_watch` job runs every 600s in the same task: it reads SEC 8-Ks and the free
news stack for the watchlist (holdings, the latest pipeline book, `data/live/watchlist.json`),
appends every event to `data/live/catalysts.jsonl` with the time first seen, and pushes an
ntfy alert for new high-materiality events or a change of macro regime. No language model,
no broker, no order path.

The `apex_scan` scheduler job runs every 1800s inside the existing "JARVIS
monitor" task and invokes no language model, which is what makes 48 runs a day
free. It ranks and notifies; it does not size, order, or write an exit plan.

**The FX trap is closed by measurement, not by heuristic.** Ledger entry 46 —
foreign filers reporting in their own currency while market cap is in USD —
surfaced twice, most recently when the first APEX scan ranked TCOM first on a
109% earnings yield. `jarvis/apex/filers.py` reads the declared reporting
currency from Tiingo's meta endpoint and discards market-cap ratios for non-USD
filers. Any new screen or ranking over the fundamentals data needs that guard
before its first result is believed.

### Confidence is computed, never asserted

`jarvis/decision/confidence.py` builds confidence from measurable components:
interval width, sample adequacy, calibration quality, data completeness, regime
similarity, provider agreement. When the inputs do not support an estimate it
returns **UNCALIBRATED** rather than a number.

It is bounded by its weakest evidence, not its average. An uncalibrated model
or an interval spanning zero caps the result no matter how clean everything
else is.

### The order pipeline (`jarvis/core/pipeline.py`)

```
STRATEGY_SIGNAL -> DATA_FRESHNESS -> MARKET_REGIME -> PORTFOLIO_STATE
-> POSITION_DUPLICATE -> RISK_MANAGER -> POSITION_SIZING -> LIQUIDITY_SPREAD
-> BROKER_REVIEW -> REVIEW_WARNINGS -> FINAL_QUOTE -> ORDER_SUBMISSION
-> ORDER_RECONCILIATION -> FILL_CONFIRMATION -> EXIT_PLAN -> JOURNAL
```

`GateLedger` records each stage's verdict, refuses out-of-order or repeated
records, and refuses submission unless every pre-submission stage passed. This
is structural, not documentary.

`jarvis/execution/engine.py` runs it. `DecisionEngine` walks the gates and has
no broker, no reference to one, and no method that could acquire one -- the
scheduler holds this. `ExecutionEngine` is the only code that submits, and it
re-derives permission from the ledger rather than reading a flag off the
outcome, so a caller cannot assert its own authorisation. Exits take a
deliberately shorter path: they clear with a broken reviewer, a tripped breaker
and a stale quote, because a safety system that traps a position has created
risk rather than removed it.

---

## Strategy lifecycle

`IDEA → RESEARCH → SHADOW → APPROVED_LIVE → PAUSED → RETIRED`, plus `REJECTED`.

A profitable backtest earns shadow trading, not capital. Promotion requires
out-of-sample expectancy net of costs, adequate sample size, deflated Sharpe,
PBO below threshold, bootstrap CI excluding zero, regime robustness, parameter
stability, benchmark-relative benefit, and a real shadow record.

Strategy identity is a hash of behaviour-defining fields. **Any material change
creates a new version** and does not inherit the approved track record.

---

## Research rules

- **Zero fabrication.** Every number in research, analysis or advice comes from
  a tool call or code run this session, with its source and as-of date; missing
  data is reported as UNKNOWN, never estimated; arithmetic is done in code; a
  quotation is copied from a retrieved document. Full contract:
  `docs/RESEARCH_PLAYBOOK.md` §1.
- **Every stock-selection or evaluation request runs the full process.** "Best
  stocks", picks, a model portfolio, rebalancing, sector or tech ideas, or the
  evaluation of a named stock or of the holdings: follow
  `.claude/skills/jarvis-screen/SKILL.md` each time -- X-ray, `jarvis pipeline`
  (or `screen --deep`), then `value`, `fundamentals`, `benford`, news and macro
  on the names that matter. Never answer from memory or from an earlier run's
  tables.
- **The `fsi-*` skills are part of that process.** `.claude/skills/fsi-*` are
  Anthropic's financial-services workflows (earnings preview and analysis,
  thesis tracker, comps, DCF, initiation, morning note, catalysts, rebalance,
  tax-loss harvesting), adapted by `scripts/install_fsi_skills.py`: data comes
  from JARVIS's own tools, ratings and price targets are replaced by the
  evidence verdict and the reverse DCF, and the output goes through `jarvis
  note`. `jarvis-screen` step 6 says which one applies when.
- **A written research note on a security goes through `jarvis note`.** `note new
  SYMBOL` builds the evidence file and the tables; Thesis and Risks are written
  by hand from those tables; `note check FILE` must PASS before the note is
  shown to the operator as finished. A number that fails is sourced, added to
  the evidence by code, or its line marked UNVERIFIED -- never reworded until
  the checker stops seeing it.
- **Council runs (`llm-council` skill) obey the same rule.** Its advisors run
  no tools and are told not to hedge, which on a market question invites
  numbers from memory. So, for any question about a security, position or
  strategy:
  1. Gather the evidence *before* convening: run `jarvis note new SYMBOL` (or
     `jarvis xray`, `jarvis fundamentals`, other read-only tools), and put the
     results, each with source and as-of date, into the framed question. The
     chairman's verdict, saved as markdown with the note's `Evidence:` line, can
     be run through `jarvis note check`.
  2. Every advisor, reviewer and chairman prompt includes this line: "Use only
     the numbers in the evidence above. Any other number you state must be
     marked UNVERIFIED, and missing data is UNKNOWN."
  3. The chairman's verdict marks every UNVERIFIED number it keeps, and the
     reviewers' blind-spot question counts an unsourced number as a blind spot.
  4. A verdict on a position is analysis for the operator, never a buy/sell
     instruction and never an input to sizing or orders (invariant 4). "Not
     'it depends'" means a clear judgment of the evidence, not a trade.
- Never treat a backtest as proof of future profitability.
- Never tune against the frozen test set. It is used once.
- Never hide failed research — everything goes in `research_ledger.jsonl`,
  append-only, including rejections.
- Always model spreads, slippage, costs, and market impact. Report NET.
- Defend against survivorship, delisting, look-ahead, and macro-revision bias.
- Use ALFRED vintages for any macro input in a backtest.
- Correct for multiple testing (deflated Sharpe, PBO, White's Reality Check,
  Hansen SPA, Holm, Benjamini-Hochberg). Choose the method *in advance* by
  purpose — `recommend_method()` — never after seeing which answer it gives.
- Baselines before complexity. Complexity must beat the baseline OOS after costs.
- Report effect size, interval and sample size beside any p-value. Statistical
  and economic significance are different claims and both are required.
- Run placebo tests. If random selection from the same universe at the same
  times does as well, the strategy has demonstrated nothing.
- Report raw *and* effective sample size. Overlapping observations are not
  independent ones.
- Every promotion needs a full `StrategyReportCard` (17 categories, all shown).
- Report the **abstention rate at 90% conformal coverage** beside any AUC. A
  model that must abstain on 86% of rows to keep its promise has a ranking tilt,
  not a tradable edge.
- Any cross-sectional panel split must pass `times` to `walk_forward_splits`. A
  row-based purge gap on a panel with N symbols per date is N times too small
  and leaks silently.
- Regime claims need three things to agree: a difference surviving correction, a
  block-permutation placebo, and two regimes with enough data. A monotonic
  ordering across buckets is what noise looks like when you sort it.
- An ensemble must beat its **best** member out of sample. Beating the average
  member is most of what averaging does.
- Fundamentals are gated on `filed`, never `end`. 31% of company-periods get
  restated, and the revised figure is the better estimate of truth and the wrong
  number for a backtest.

### Statistical toolkit (`jarvis/statistics/`)

`bootstrap` (moving-block, stationary, circular, BCa) · `significance`
(Newey-West HAC, effective sample size, economic significance) ·
`multiple_testing` (Bonferroni, Holm, BH, Reality Check, SPA) · `permutation`
(sign-flip, random selection, random timing, contribution concentration) ·
`calibration` (Platt, isotonic, ECE, Brier, reliability curves) · `conformal`
(split, adaptive, Mondrian classification sets) · `regime_conditional`
(trailing-quantile regimes, block placebo, per-regime intervals) · `volatility`
(from Tsay, *Analysis of Financial Time Series*: Ljung-Box, ARCH-LM, EWMA,
GARCH(1,1) with mean-reverting k-day forecasts, Parkinson / Garman-Klass /
Rogers-Satchell / Yang-Zhang range estimators, Roll spread, VaR by four methods
reported as a range).

Two lessons from Tsay now apply everywhere. Returns are uncorrelated but not
independent: volatility clusters, so a one-year equal-weight vol reacts to a
regime change months late. And the square-root-of-time rule holds only for a
zero-mean IGARCH; for a multi-day horizon, sum the GARCH forecasts. Read OHLC
with `adjustment="split", adjust_ohlc=True` and use `adj_close`: the raw `close`
across a split is a fictitious -90% day. The nightly `volatility_daily` job
writes `data/research/volatility/`; it is research only, and the registered
paper experiment keeps its 252-day stops.

All assume dependent data, because financial returns are. Unit-tested against
synthetic data with known answers.

---

## Testing rules

- `pytest` must pass before any commit.
- Tests never contact a broker or paid provider; sockets are blocked in
  `conftest.py`.
- Safety invariants live in `tests/safety/` and are non-negotiable.

---

## Commands

```powershell
cd C:\Users\you\jarvis

.\jarvis.cmd health                 # provider health
.\jarvis.cmd status                 # autonomy + risk state
.\jarvis.cmd policy                 # print active risk policy
.\jarvis.cmd universe refresh|stats|on YYYY-MM-DD
.\jarvis.cmd broker authorize|status|test|logout
.\jarvis.cmd xray --account 0001     # risk X-ray of the real account (read-only)
.\jarvis.cmd fundamentals --held     # SEC figures cross-checked vs a free vendor
.\jarvis.cmd value NVDA              # reverse DCF, sensitivity grid, comps (no fair-value guess)
.\jarvis.cmd note new VST            # evidence file + note skeleton (data/research/notes)
.\jarvis.cmd note check FILE.md      # FAIL on any number not traceable to the evidence
.\jarvis.cmd holdings --account 0001 # review each holding vs evidence (run xray first)
.\jarvis.cmd refdata refresh|status  # Damodaran ERP/industry betas and JKP factor themes
.\jarvis.cmd benford NVDA CF         # Benford first-digit screen on the newest 10-K (prompt, not proof)
.\jarvis.cmd screen --deep --tech    # factor screen; --deep adds valuation, filings, downside
.\jarvis.cmd optimize VOO MU CF ...  # max-diversification weights under stated constraints
.\jarvis.cmd pipeline --include MU   # the whole process, ending in a fabrication-checked report
.\jarvis.cmd context [SYMS] [--learn] # macro regime, 8-K catalysts, tagged news; outcomes by event type
.\jarvis.cmd stop-trading --reason "..."   # kill switch
.\jarvis.cmd resume-trading                # operator only

.\.venv\Scripts\python.exe -m pytest -q   # run tests
```

**The same tools over MCP.** `jarvis/mcp_server.py` exposes the research commands as
read-only tools (`mcp__jarvis__xray`, `holdings`, `fundamentals`, `value`, `benford`,
`evaluate_stock`, `screen`, `optimize`, `pipeline_latest`, `pipeline_run`,
`pipeline_status`, `context`, `context_briefs`, `context_learn`, `recent_catalysts`, `note_new`,
`note_check`, `refdata_status`, `status`), registered for every Claude Code session in
this folder by `.mcp.json`. Prefer the tools over shell commands when they are
available. There is no order, cancel or broker-write tool, and
`tests/safety/test_mcp_server_readonly.py` keeps it that way.

Never use `Activate.ps1` on this machine: the execution policy is Restricted, so
activation is refused and `python` then silently resolves to the Windows Store
stub, producing a misleading `ModuleNotFoundError` for a dependency that is in
fact installed. `jarvis.cmd` is a batch file and is not subject to the policy.

---

## Repository map

```
jarvis/
  config.py            settings, secrets, autonomy resolution
  core/                domain: clock, provenance, market, portfolio, orders,
                       pipeline, signals, events, regime, strategy, enums
  providers/           base protocols, errors, quota, health, clients, registry
  risk/                policy, breakers, manager
  intelligence/ research/ decision/ portfolio/ scheduler/
  apex/                the position-taking layer. Does not look for an edge;
                       decides how much to hold given a conviction ranking and
                       an explicitly assumed one. greeks, conviction, leverage,
                       sizing, sleeves, exits, scan, datafeed, filers, notify
  execution/           engine.py: DecisionEngine (gates, cannot submit)
                       and ExecutionEngine (the ONLY code that submits)
  dashboard/ storage/ cli/                    (dashboard/ is an empty package; alerting/ holds outbox.py)
config/risk_policy.yaml    HARD LIMITS — operator-only
strategy_registry.yaml     strategy states and allocations
research_ledger.jsonl      append-only experiment record
docs/                      ROBINHOOD_CAPABILITIES.md, FUTURE_DATA_GAPS.md
tests/unit/ tests/safety/ tests/integration/
```

Update `PROJECT_STATE.md` at the end of every substantial session.
