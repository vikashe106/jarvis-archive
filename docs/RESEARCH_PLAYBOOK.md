# RESEARCH_PLAYBOOK.md
> **Qualification added 2026-12-12.** Historical trial counts, account figures and data-cost
> scenarios below are dated. The operator excludes EODHD from the current hurdle. Retain implementation
> costs. See `research_ledger.jsonl` entries 45, 48 and 56. Correcting split look-ahead changed measured
> equal-weight excess versus SPY over 20 sessions from −0.61% to −0.25%. Earlier universe-dependent
> estimates require qualification. No trial was reclassified. See `docs/SYSTEM_MAP.md` for current paths.

How JARVIS researches equities and builds portfolios from here on. Written
2026-11-28. It sits on top of `CLAUDE.md` and `docs/WHAT_WE_FOUND.md`, and
does not repeal them.

**The premise.** Twenty pre-registered trials found no tradeable return edge in
the data this project can afford. So the job changes. JARVIS is no longer
trying to find an edge. It is trying to make the operator's research **faster,
more complete, and impossible to contaminate with invented numbers**, and to
make the portfolio **deliberately sized**: concentration, correlation, sector
and leverage are chosen, not accidental.

Personal account figures (positions, P&L) never go in this file or in git.
They live under `data/research/`, which is gitignored.

---

## 1. The zero-fabrication contract

This section is non-negotiable and comes first because everything else
depends on it. One invented number poisons every conclusion built on it.

**Why LLMs fabricate in finance, and how bad it is.** FinanceBench (Islam et
al., 2023; 10,231 questions over 361 public filings) found GPT-4-Turbo answered
only about 11% correctly with no documents. With retrieval, it still failed a
large share. The lesson is not "use a better model". A language model's memory
is not a database, and any figure it produces from memory is a guess dressed
as a fact. Grounded setups do far better, but grounding reduces the error
rather than removing it, so verification stays mandatory.

**The rules.**

1. **Numbers come from tools, never from the model.** Every price, ratio,
   financial line item, date or count must come from a tool call (a broker
   read, a provider API, an SEC filing, or code run on one of those) in the
   same session. A model may *explain* a number; it may not *supply* one.
2. **Every number carries provenance:** source, endpoint or filing (accession
   number for SEC), the period it covers, and the retrieval time. JARVIS's
   `Provenance` type already does this for code paths; research notes must do
   it by hand until a tool does.
3. **Arithmetic is done in code, not in prose.** DCFs, ratios, returns,
   correlations, sizing: Python computes them, and the model reports what
   Python printed. A number that was "worked out" in a sentence is not
   accepted.
4. **Missing is a value.** If a figure is unavailable, it is reported as
   `UNKNOWN (reason)`, never estimated, interpolated or filled with a
   "typical" value. APEX already refuses to impute (UNSCORED below 60%
   coverage); research notes follow the same rule.
5. **Two sources for anything decision-critical.** Market cap, shares
   outstanding, latest EPS, and anything that drives a size: check it against
   a second provider or the filing. A disagreement over 2% is flagged rather
   than averaged. Ledger entry 46 (TCOM at a "109% earnings yield", a
   currency error) is what happens when one source is trusted.
6. **Primary source wins.** SEC filing > company release > independent
   reporting > aggregator feed > model. Analyst consensus is an input, never
   truth. 13F and Form 4 are delayed filings; they describe the past.
7. **Quotes are quotes.** A direct quotation from a filing, transcript or
   letter must be copied from a retrieved document, and cite it. A remembered
   quotation is treated as fabricated until it is retrieved.
8. **Stale data is refused, not used** (safety invariant 10). Every number in
   a research note shows its as-of date.
9. **The model states what it did not check.** A research answer ends with
   what was verified, what came from a single source, and what is unknown.

**Where an LLM is genuinely useful** (and where hedge funds use it, §6):
reading long filings and transcripts to *locate* figures and passages, which
code then extracts; writing and debugging the analysis code; summarising
risks and changes between filings, *with citations*; generating hypotheses
and screens to test; explaining results. It is a research accelerator, not an
oracle.

---

## 2. How professional investors evaluate an equity

There is no single method. Serious shops layer several, and each layer is
meant to catch the errors of the one before. JARVIS mirrors that.

| Layer | Question | What it uses | In JARVIS today |
|---|---|---|---|
| Business quality | Is this a good business? | ROE/ROIC, margins and their stability, FCF conversion, leverage, interest cover | APEX `quality` dimension; `mac/valuation.py` |
| Valuation | Is the price reasonable for that business? | DCF, reverse DCF, comparable-company multiples (EV/EBITDA, P/E, P/FCF vs peers), yield | APEX `valuation`; `mac/dcf.py` (forward + reverse) |
| Sensitivity and scenarios | How wrong can I be and still be OK? | DCF grids over growth and discount rate; bear/base/bull; margin of safety | `mac/dcf.py` margin of safety; **grid not built** |
| Expectations | What is the market already pricing? | Reverse DCF implied growth; estimate revisions; earnings surprise | `mac/dcf.py`, `mac/earnings_revision_engine.py` (snapshot-only, not point-in-time) |
| Qualitative | Moat, management, capital allocation, risks | 10-K business and risk sections, MD&A, proxy, transcripts, insider activity | `mac/insider_signal.py`; filing reading is manual |
| Technical | Is now a terrible moment? | Trend vs 200-day, drawdown, volatility, liquidity | APEX `trend` (low weight), `sma200.py` |
| Sentiment and positioning | Is it crowded? | Options skew/term structure, short interest, news tone | APEX `options_risk`, `crowding` |
| Regime | What environment are we in? | Breadth, trend, VIX, yield curve, credit spreads | `market_bias` (Mac), `jarvis/core/regime.py` |

Two lessons from this project's own evidence set the weights. **Trend
predicts nothing here but limits drawdowns** (Faber SMA200 on SPY: no return
gain; max drawdown cut from −55.2% to −24.5%). And **news sentiment alone is
never alpha.** Valuation and quality carry the most weight because filings
settle them.

---

## 3. Portfolio math

### 3.1 Position size

What practitioners actually do varies widely, so here is the range rather
than one rule:

- **Diversified US mutual funds** are legally bound by the 1940 Act §5(b)(1)
  "75-5-10" test: on 75% of assets, no more than 5% in one issuer.
- **Concentrated investors** go far beyond that. About 67% of Berkshire's
  roughly $263B equity book sat in five companies as of March 2026, with Apple
  around 22%. Buffett's own case (1993 letter) is that concentration forces
  deeper study. The caveat that matters: Berkshire can watch its largest
  holding halve and keep compounding; an individual with most of their
  savings in five names cannot.
- **Risk-based sizing** is what quant and multi-manager shops use: size so
  each position contributes a chosen share of portfolio *risk*, not dollars.
  A 64%-vol stock at 10% of the book carries far more risk than a 17%-vol
  index fund at 30%.
- **Kelly** sizing maximises long-run growth but needs a measured edge, which
  this project does not have. That is why APEX prints its `max_assumed_edge`
  next to every size. Practitioners who use Kelly use a fraction of it (a
  quarter to a half).

**JARVIS default:** report both dollar weight and risk contribution for every
holding, and flag any position whose risk share exceeds twice its dollar
share. The hard caps are in `config/risk_policy.yaml` and only the operator
changes them.

### 3.2 Correlation and sector

Sector labels undercount concentration. Two "different sector" stocks bought
for the same reason (AI capex, for instance: a chipmaker, a cloud platform, a
power producer selling to data centres) move together. So measure it:

- pairwise correlation of daily returns, 6 months or more, real trading days
  only (interpolated bars excluded)
- beta to SPY and to the relevant sector ETF (SMH, XLK, XLU...)
- **look-through**: an S&P 500 fund is itself heavily weighted to large tech,
  so holding it beside NVDA or GOOG adds to the same exposure
- largest eigenvalue share of the correlation matrix (100% means one single bet)

### 3.3 Optimisers: what they are good for

- **Markowitz mean-variance with sample means is not a tool for picking
  weights.** DeMiguel, Garlappi and Uppal (2009) tested 14 mean-variance
  variants against plain 1/N across seven datasets. None beat it consistently
  out of sample, because expected returns cannot be estimated from the history
  available. They estimate around 3,000 months would be needed for 25 assets.
  A max-Sharpe optimiser fed six months of returns loads into whatever went up
  last, and flips when the window moves. JARVIS shows it only to demonstrate
  that instability.
- **Minimum variance** needs no return forecast and is the honest use of the
  optimiser: "given these holdings, what is the least volatile mix?"
- **Risk parity / equal risk contribution** also needs no return forecast and
  answers "what would each holding have to be for none to dominate risk?"
- **1/N** is the baseline every scheme must beat after costs.

### 3.4 Leverage

The default is **none**. Margin turns a drawdown into a forced sale at the
worst price, and **leveraged ETFs decay** in volatile, sideways markets:
daily-reset products lose to volatility even when the underlying ends flat.
This project's DECISIONS already treats leveraged and inverse ETF decay as
something to model explicitly. Robinhood stops are regular-hours only, so
overnight gaps on leveraged products are unhedgeable. Any use of leverage
needs a written rule, a size, and an exit before the position is opened.

### 3.5 Expected move from implied volatility

VIX is the market's 30-day implied volatility for the S&P 500, quoted
annualised in percent. Scale it by the square root of time:

    1-sigma move over N trading days ≈ VIX/100 × sqrt(N / 252)

At VIX 24: about ±1.5% for a day, ±3.4% for a week, ±6.9% for a month. A
1-sigma band contains roughly two days in three; it is a scale, not a cap.
Fat tails mean 3-sigma days happen far more often than a normal distribution
suggests. For one stock, use that stock's own option-implied volatility, not
VIX. For a portfolio, multiply by its beta as a first approximation.

---

## 4. Regimes

A regime label is useful only as a **risk dial**, not a forecast. This
project's rule stands: a regime claim needs a difference that survives
multiple-testing correction, a block-permutation placebo, and enough data in
each regime. Practical use:

- **Risk-off** (most indexes below their 50-day, VIX elevated, breadth weak):
  favour smaller new positions, wider cash buffer, no new leverage, and no
  adding to a loser without a fresh thesis.
- **Risk-on:** normal sizing. It is not permission to concentrate.
- Inputs JARVIS already has: index trends, VIX, the 10y-2y curve, sector
  breadth (`mac/market_bias.py`), FRED/ALFRED macro, and the Faber SMA200
  rule on SPY.

---

## 5. Data stack and fallback

Free tiers are small individually and useful together.
`jarvis/providers/free_stack.py` already routes requests across providers in
quality order, counts each call against that provider's published free limit,
caches to disk, and falls through on budget exhaustion or failure. Its limits
were measured on the operator's own keys on 2026-09-23:

| Provider | Free limit (measured) | Best used for |
|---|---|---|
| SEC EDGAR (XBRL company facts, filings) | ~10 req/s with a User-Agent | **Primary** for fundamentals, insider (Form 4), 13F |
| FRED / ALFRED | ~120/min | Macro and regime, point-in-time vintages |
| Robinhood MCP (read-only) | n/a | Positions, quotes at decision time, option chains |
| Finnhub | ~60/min | News, profiles, some fundamentals |
| Twelve Data | 8/min, 800/day | Daily bars fallback |
| Massive (formerly Polygon) | 5/min | Daily bars (2y), news |
| FMP | 250/day | Movers, earnings calendar, statements fallback |
| Alpha Vantage | 25/day, 5/min | News with ticker sentiment, earnings estimates |
| Alpaca (if keys set) | ~200/min | Bars, Benzinga news |
| yfinance (unofficial) | unpublished | Additional input and cross-check, and the Mac tools' default; never the sole source of a quoted figure |

**Gaps to close (roadmap §7):**

1. FreeStack has no **fundamentals** chain. It should be SEC XBRL first, then
   FMP, then Alpha Vantage, then yfinance, with the currency guard from
   `jarvis/apex/filers.py` applied to every one of them.
2. FreeStack has no **quote** chain. It should be Robinhood, then Finnhub,
   then Twelve Data, with the freshness check.
3. APEX, the Mac `price_source.py` and the dashboard each fetch data their
   own way. One data layer should serve all three, so every number has the
   same provenance and the same guards.
4. A **cross-check** mode that fetches decision-critical fields from two
   providers and flags disagreement (rule 5 above).

Paid data is still deferred. `docs/FUTURE_DATA_GAPS.md` governs any purchase.

---

## 6. How funds use AI, and how JARVIS should

Reported practice, mostly from secondary sources, so treat the specifics as
indicative:

- An AIMA survey (Sept 2025, 150 managers) is reported as finding 95% using
  generative AI at work, but mostly for research productivity.
- **Man Group** runs "AlphaGPT", which proposes signals, writes the code,
  backtests, and hands results to the firm's normal human review. It
  partnered with Anthropic in February 2026.
- **Balyasny** built an internal assistant (BAMChatGPT) used by most of its
  investment teams.
- **Bridgewater's** AIA Labs runs a machine-learning fund alongside human
  investors.
- **The sceptical view, from the top:** Ken Griffin (Citadel) was reported in
  October 2025 saying generative AI had not yet meaningfully improved
  industry returns.

The pattern that repeats: **AI generates and accelerates; deterministic code
tests; humans approve.** That is already this project's architecture (safety
invariant 4: an LLM output never becomes an order).

**Choosing the Claude setup for research** (current lineup as of November
2026):

- **Default: Claude Opus 5.5 at `high` effort** for reading financials,
  building DCFs, writing backtests and reviewing results. Its default effort
  is `medium`, so set `high` explicitly for anything numeric.
- **Claude Fable 5.2,** Anthropic's most capable model, for the hardest
  multi-step work: a full company teardown, auditing a model's assumptions,
  or long agentic research runs. It costs roughly twice Opus 5.5 per token.
- **Claude Haiku 5.5** for bulk, low-stakes work: classifying hundreds of
  headlines, tagging filings. It never does the numbers that drive a size.
- **Effort, not model, is the first dial:** use `high` for analysis, `low`
  for chat. Per the vendor's guidance, raising to `max` pays only on genuinely
  hard problems.
- **Grounding features that directly reduce fabrication:** tool use (the
  model calls a data API rather than recalling), document citations (answers
  quote the exact passage of a filing passed in), code execution (arithmetic
  done in code), and web search with domain allow-lists (e.g. sec.gov only).

---

## 7. Roadmap

In order, each step producing something that runs and has been seen to run
(per `NEXT.md`: a test passing is not the same as a job working).

1. **Portfolio X-ray command** — BUILT 2026-11-28 (`jarvis xray`,
   `jarvis/portfolio/xray.py`). Reads the Robinhood positions read-only and
   prints dollar weight, risk contribution, beta, correlation, sector,
   1/N, minimum-variance and equal-risk comparisons, and the VIX expected move,
   all with provenance. Not yet done: ETF look-through (VOO's own NVDA weight).
2. **Fundamentals cross-check** — BUILT 2026-11-28 (`jarvis fundamentals`,
   `jarvis/research/crosscheck.py`). SEC companyfacts is the value; FMP
   statements (then Finnhub's parsed 10-K, then sibling share classes) are the
   check, matched period by period. What the first run found: Alpha Vantage's
   overview is premium-only; FMP's free tier serves some tickers (NVDA, GOOGL)
   and returns 402 for others (VST, S); vendors publish a quarter from the
   earnings 8-K before any 10-Q exists; and the project's revenue chain picks
   ASC 606 contract revenue, which for VST is 0.86% below the income-statement
   total.
3. **Reverse DCF, sensitivity grid and comps** — BUILT 2026-11-28
   (`jarvis value SYMBOL`, `jarvis/research/dcf.py`). Inputs are SEC TTM
   figures (year + YTD − prior YTD, every leg cited), debt and cash from one
   balance-sheet date, diluted shares, bar-store price, FRED 10-year yield and a
   two-year weekly beta; the equity risk premium, terminal growth and central
   growth are printed as ASSUMPTION. The headline is the growth the price
   implies, not a fair value. Comps: same SIC code, nearest revenue, current
   prices; non-USD reporters and peers whose filings end over 500 days ago are
   skipped with the reason. Known gap: EDGAR's company-level data stops early
   for combined parent-and-subsidiary filers (Dominion, NextEra), shown as
   "(older period)".
4. **Research notes with a fabrication checker** — BUILT 2026-11-28
   (`jarvis note new|check`, `jarvis/research/note.py`). `new` writes an
   evidence JSON (cross-check, valuation, comps, position) and a note whose
   tables come from it; `check` fails any number that is not a correct rounding
   of an evidence value, unless its line says ASSUMPTION, UNVERIFIED or UNKNOWN.
   Prose arithmetic fails by design. First real note (VST): 89 numbers, all
   traced; a planted "EBITDA of $6.5B" was caught.
5. **One data layer** — FIRST SLICE BUILT 2026-11-29 (`jarvis/datalayer.py`).
   Prices (bar store, else Robinhood daily bars read-only, whole series),
   SEC filings (refreshed weekly), FRED and the FreeStack, every value with its
   source. `jarvis xray`, `value` and `note` use it instead of three private
   copies. `mac/jarvis_bridge.py` puts the Mac tools on it where the data exists
   (this PC): `price_source` tries the bar store first, and
   `valuation.fetch_fundamentals` replaces yfinance's FCF, cash, debt, shares,
   margin, price and beta with SEC / bar-store figures, labelling what stays
   on yfinance (analyst estimates, P/E). On a Mac without the data nothing
   changes. Not yet moved: APEX's `datafeed.py` and the dashboard's direct
   FreeStack use -- both already read the same stores, so the gap is shared
   code, not different numbers.
6. **Real book in the evaluator, and a holdings review** — BUILT 2026-11-29.
   `jarvis xray` now writes `data/real/book.json` (masked accounts, positions,
   totals). Through `mac/jarvis_bridge.real_book()` the Mac evaluator sizes
   against it: bankroll is the real Robinhood equity (it had been a phantom
   $10,000 default on this PC) and open risk is the real positions, with every
   unknown stop flagged; a book older than 3 days is ignored. `jarvis holdings`
   reviews each position -- weight vs risk share, the filing cross-check, the
   implied growth against the reported record, multiples against peers -- and
   raises review prompts at printed thresholds (risk 1.5x weight; implied
   growth over 10 points above the 3-year revenue CAGR). Prompts are questions,
   never orders; the markdown it writes passes `note check`. Not yet: stop
   levels (unknown to JARVIS, so loss-at-stop is UNKNOWN) and accounts known only from a CSV export.

---

## Sources

- FinanceBench: arxiv.org/abs/2311.11944; Patronus AI launch,
  prnewswire.com/news-releases/patronus-ai-launches-industry-first-llm-benchmark-for-finance-to-address-hallucinations-301990858.html
- DeMiguel, Garlappi, Uppal (2009), RFS 22(5): econpapers.repec.org/RePEc:oup:rfinst:v:22:y:2009:i:5:p:1915-1953
- 1940 Act §5(b)(1): law.cornell.edu/uscode/text/15/80a-5; SEC staff report, sec.gov/files/staff-report-threshold-limits-diversified-funds.pdf
- Berkshire concentration: fool.com/investing/2026/07/21/warren-buffett-keeps-67-of-berkshires-263-billion/; advisorperspectives.com/articles/2026/05/08/buffetts-big-bets-haunt-abel-era-berkshire
- AI at funds: thetranscriptdesk.substack.com/p/one-of-the-worlds-largest-hedge-funds; en.wikipedia.org/wiki/Balyasny_Asset_Management; tommasomariaricci.com/blog/ai-for-hedge-funds; ai-street.co/p/how-hedge-funds-and-market-makers
- Free API limits: measured on the operator's keys (free_stack.py docstring, 2026-09-23); cross-checked against blog.wisesheets.io/best-stock-and-financial-data-apis/ and dev.to/nexgendata/best-free-stock-market-apis-and-data-tools-in-2026-a-developers-honest-comparison-1926
