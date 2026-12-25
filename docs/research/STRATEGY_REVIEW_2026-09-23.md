# JARVIS strategy review — research agenda for aggressive PAPER experimentation

As of 2026-09-23. Scope: the paper trader only. Nothing here authorizes a real
trade, or a change to any real account.

Labels: **established** (replicated, peer-reviewed), **mixed evidence**,
**speculative**. "Verified" = I checked it in this session; "as reported" = a
paper's own number I have not reproduced; "proposed" = my rule, not tested.

---

## 0. Verified facts that change the plan (checked today)

| Fact | Status | Consequence |
|---|---|---|
| Alpaca's free key returns **SIP (consolidated) 1-minute bars back to 2016**, **historical SIP NBBO quotes**, and daily SIP bars for SSO/SPXL/TQQQ from 2016 | verified (live API calls) | Intraday research on real consolidated prices and real spreads costs $0. Leveraged-ETF tests use the actual products, not synthetic leverage. |
| PDT $25k minimum eliminated, effective 2026-06-04 ([SEC approval](https://www.schwab.com/learn/story/sec-approves-scrapping-25000-day-trader-minimum), [FINRA 26-10](https://www.finra.org/rules-guidance/notices/26-10)); Robinhood reported implementing day one ([source](https://www.tradingsim.com/blog/day-trading-on-robinhood-pros-and-cons), secondary) | verified rule; Robinhood status secondary-sourced | Intraday strategies are no longer blocked. In a **cash** account the binding limit is **T+1 settlement**: $2k can be deployed once per day without good-faith violations. |
| Ledger 35: Robinhood fills measured **median 0.88 bps one-way, mean 10.87 bps**, the mean dominated by tail fills (one outlier moved it 17 bps) | verified (your ledger) | 21.6 bps round trip is a conservative *universe* average. SPY/QQQ spreads are ~1 cent on $700+ (~0.15 bps half-spread). Instrument-specific costs decide viability; see §2. |
| Ledger 39 already REJECTED the earnings-announcement premium (−5.1 bps net vs SPY) | verified | The earlier reviewer's "expected earnings-month exposure" idea is not new; dropped. |
| Ledger 43: at the registry bar the detection floor is **~4%/yr** for monthly-style strategies | verified | Daily-decision strategies with low per-trade noise reach power far faster; they are the efficient place to spend research. |
| H-506e686213 (TSMOM) and H-0447477652 (dual momentum) were **monthly** decisions | verified (registry) | Intraday continuation is a different horizon and mechanism, not a rerun. |
| Pre-FOMC drift largely disappeared after 2015 ([Kurov, Wolfe, Gilbert](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3134546)) | mixed evidence | Not proposed. |

---

## 1. Where JARVIS has the best opportunity

**Diagnosis.** Every rejection so far is a *daily-bar, cross-sectional ranking*
of a universe that trails SPY by a size effect, judged at monthly-ish horizons
where the detection floor is ~4%/yr. That combination is the hardest place in
finance for a retail system: the signals are crowded, the horizon is slow, and
the test cannot see a 1-2%/yr edge even if it exists.

**Where small size genuinely helps (established in principle):**
- **Capacity is irrelevant.** Edges too small for institutions (a few bps a day
  in a liquid ETF, small-cap event drift) are fully available to $2k-$15k.
- **Liquid index ETFs have near-zero costs** for a small order (~1 bp round
  trip), so thin intraday edges are not automatically dead.
- **Discretion over participation.** A small book can sit out most days and act
  only on qualifying events.

**Where it does not help:** speed on news (retail feeds arrive seconds to
minutes late; do not compete for the first milliseconds), private information,
and spreads on illiquid names (ledger 34: the gross edge lived in expensive-to-
trade names).

**The component with the most room:** in order,
1. **Selection by event, not ranking.** Trade days/names where something
   observable happened (unusual opening volume, fresh filings, index-level
   intraday conditions) instead of ranking 2,250 names monthly.
2. **Execution and cost.** The median fill is 0.88 bps but the mean is 12x
   that: the tail (resting orders, stale fills) is where money leaks.
3. **Exits.** H-ac7f073b6c showed 410/420 trades ended at the time stop: the
   triple barrier is decorative. Exits should match each signal's horizon.
Sizing matters for the aggressive track but cannot rescue a zero-edge signal.

**Most promising directions (ranked):**
1. **Late-session index continuation in SPY/QQQ** (intraday; mixed evidence;
   cheapest decisive test; ~2,600 post-2016 trading days available free).
2. **"Stocks in play" long-only opening-range entries, with a news ablation**
   (intraday; practitioner evidence, replication concerns; learns whether
   unusual volume and news carry information).
3. **Opportunistic insider purchase clusters** (2-20 days/monthly; established
   in-sample, mixed post-publication; free EDGAR Form 4 with acceptance times).
4. **Execution-quality program** (not alpha: it decides whether 1-3 live).
5. **Turn-of-month index exposure** (calendar; established historically, mixed
   recently; low frequency; mainly a leveraged-sleeve question).

---

## 2. Strategy experiments

Families (Holm-corrected within each; variants are NOT independent evidence):
**F1 intraday index continuation** (E1), **F2 news/volume-conditioned stock
events** (E2, E3), **F3 insider filings** (E4), **F4 calendar** (E5),
**F5 execution** (E6). Every parameter below is **proposed and experimental**.

### E1. Late-session continuation in SPY/QQQ (F1) — priority 1

1. **Source.** Gao, Han, Li, Zhou, *Market intraday momentum*, JFE 2018
   ([doi](https://doi.org/10.1016/j.jfineco.2018.05.009)); Baltussen, Da,
   Lammers, Martens, *Hedging demand and market intraday momentum*, JFE 2021
   ([pdf](https://www3.nd.edu/~zda/intramom.pdf)). Peer-reviewed. Post-
   publication: Rosa, *Understanding intraday momentum strategies*, J. Futures
   Markets 2022 ([link](https://onlinelibrary.wiley.com/doi/abs/10.1002/fut.22375))
   reports unconditional predictability weakening out of sample, with
   threshold (strong-signal) versions holding up better. **Mixed evidence.**
2. **Mechanism / other side.** Late-day rebalancing by leveraged/inverse ETFs
   and delta-hedging option dealers trades *with* the day's move (Baltussen);
   informed traders who arrive late (Gao). The other side is the hedger forced
   to trade in the direction of the move near the close.
3. **Distinct from rejections.** TSMOM and dual momentum were monthly
   decisions on daily data; the 30-feature study (ledger 31) used daily bars
   over 2-20 days. This is a single-day, 30-minute holding, index-only effect.
4. **Instruments/universe.** SPY, QQQ (fixed; no survivorship issue). Aggressive
   variant: SSO/SPXL (2x/3x S&P), QLD/TQQQ (2x/3x Nasdaq), actual SIP prices.
5. **Signal.** r1 = (price at 10:00 ET − prior close) / prior close. (Gao's
   first half-hour includes the overnight gap.) Optional second predictor
   r_penultimate = return 15:00-15:30 (Gao report it adds information).
6. **Information at decision time.** Everything up to 15:30 ET. No full-day
   volume, no later data.
7. **Entry.** 15:30:00 ET, marketable limit at ask + 1 tick; decision-to-order
   delay modelled as 2-5 s using SIP quotes.
8. **Exit.** 15:59:30 ET marketable limit (avoid the closing auction in v1;
   test MOC as variant). **Flat overnight always.** Invalidation: none intraday
   in v1 (the holding period is 30 min).
9. **Parameters (proposed).** Long only if r1 > +θ, θ ∈ {0, +0.25σ₂₀, +0.5σ₂₀}
   where σ₂₀ is the 20-day std of r1 (preregister the three; Holm over them).
10. **Long-only.** Take positive-signal days only; flat otherwise. Leveraged
   ETFs appropriate to test (liquid, intraday only, no overnight decay).
11. **Published effect.** As reported: first half-hour predicts last half-hour
   with R² ≈ 1.6% (1993-2013); the timing strategy is long-short and reported
   an annual return of a few percent with Sharpe ≈ 1 (verify in the paper
   before relying on it). **Long-only, cash-financed, post-2016 effect: unknown.**
12. **Net estimate.** Unknown. Break-even: mean last-half-hour return on signal
   days must exceed round-trip cost: ~1 bp (SPY measured spread, to verify from
   SIP quotes) or 21.6 bps (baseline). **At 21.6 bps this cannot work** (the
   last half-hour's typical move is tens of bps); at ~1 bp it can if the
   conditional mean is a few bps. Report both.
13. **Decay.** Documented weakening (Rosa 2022). Crowding plausible (well-known).
14. **Data.** Alpaca SIP 1-min bars 2016-2026 (verified free), SIP quotes for
   spreads (verified free). Nothing missing.
15. **Tests.** Benchmark: flat (cash) and SPY buy-and-hold per exposure-hour.
   Placebo: same rule on randomly shifted 30-min windows (e.g., 12:00-12:30)
   and on signal-sign-shuffled days. Hurdle: net mean > 0 with stationary-
   bootstrap 95% CI excluding 0 on 2021-2026 (post-Rosa sample, read once),
   2016-2020 as development. Falsifier: CI includes 0 at the measured cost, or
   placebo windows match. Inconclusive: positive point, CI spans 0 → continue in
   paper, no promotion.
16. **Frequency/power.** ~250 decisions/year, ~50% long days. With a 30-min
   return sd ≈ 25-35 bps (to measure), a 3 bp conditional mean needs roughly
   800-1,200 independent days for t≈3 → the 2016-2026 history is enough for a
   decisive answer; prospective paper alone would take years.
17. **Cheapest decisive test.** One script over data already accessible: ~1 day
   of work, $0.

### E2. "Stocks in play" long-only opening-range entries (F2) — priority 2

1. **Source.** Zarattini, Barbon, Aziz (SSRN 4729284, working paper,
   [link](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4729284)); Zarattini
   & Aziz on QQQ (SSRN 4416622). **Speculative / practitioner.** Reported
   headline results use long AND short trades and leverage up to 4x (as
   reported). Replications: selection by opening relative volume does most of
   the work; an independent QQQ replication found ~76% of PnL in 2022 alone and
   break-even at ~2.2¢/share slippage
   ([repo](https://github.com/giovannibrusco/zarattini-2023-orb-qqq)).
2. **Mechanism.** Unusual early volume marks stocks with fresh information;
   continuation after information arrival is slow when attention is limited.
   Other side: liquidity providers and late/mean-reverting traders.
3. **Distinct from rejections.** ICT patterns (ledger 20) and price features
   (ledger 31) were daily-bar, multi-session. This is same-day, selected by
   intraday relative volume, flat by close. The breakout rule IS a price
   pattern: count all ORB variants as one family and state that overlap.
4. **Universe.** Point-in-time: all common stocks with prior-day close > $5 and
   20-day average dollar volume > $10M, computed only from data before the
   session. **Survivorship:** include names later delisted — requires verifying
   that Alpaca serves bars for delisted symbols (unverified) or using Massive's
   delisted list (2y).
5. **Rule.** At 09:35 ET: RVOL₅ = volume 09:30-09:35 / mean of the same window
   over the prior 14 sessions. Candidates = top 20 by RVOL₅ with RVOL₅ ≥ 2 and a
   positive first 5-min bar (close > open). Buy stop at the 5-min high + 1¢.
6. **Info at decision.** Only the first 5 minutes and prior days.
7. **Entry.** Stop-limit at range high + 1¢, limit +0.1%; unfilled by 10:30 →
   cancel. Model partial fills and gap-through.
8. **Exit.** Stop at the range low (or 0.1×ATR₁₄ below entry, preregister one);
   exit at 15:55 ET; no overnight. No re-entry the same day.
9. **Parameters.** 5-min range, top 20, RVOL ≥ 2 (experimental).
10. **Long-only.** Yes by construction. Leveraged ETFs not applicable
    (single-stock); aggressive track = concentration (top 5, larger size).
11. **Published effect.** Long-short, leveraged; long-only not separately
    established. **Unknown.**
12. **Net.** Unknown; per-trade costs matter far more here (small-cap spreads
    of 5-30 bps). Break-even to report per spread bucket.
13. **Decay.** Retail ORB popularity is high; 2022 concentration is a red flag.
14. **Data.** Alpaca SIP 1-min bars for thousands of symbols (free, rate-
    limited, a multi-day pull), SIP quotes for spread at entry.
15. **Ablations (preregistered, the news question):** (a) price/volume only
    (the rule above); (b) news only: names with a fresh Benzinga headline
    (Alpaca news `created_at` 04:00-09:30 ET) regardless of RVOL, same entry;
    (c) combined: (a) ∩ (b). Benchmark: SPY same-session; placebo: same number
    of random names from the eligible universe with the same entry mechanics.
    Holm across a/b/c. Falsifier: no arm beats placebo at the preregistered bar.
16. **Frequency.** ~20 candidates/day, but outcomes share market moves: power
    counts **days** (~2,500), not trades. Decisive on history.
17. **Cheapest decisive test.** Build the point-in-time RVOL universe (data pull
    is the cost), then one backtest with the three arms.

### E3. Positive-news short-horizon continuation (F2) — priority 4

Heston & Sinha, *News vs. Sentiment*, FAJ 2017
([doi](https://doi.org/10.2469/faj.v73.n3.3); [working paper](https://www.federalreserve.gov/econresdata/feds/2016/files/2016048pap.pdf)).
**Mixed evidence** for a free-feed long-only adaptation: the paper used a
proprietary sentiment engine; daily news predicts 1-2 days, weekly-aggregated
news predicts longer, and **negative** news is incorporated more slowly than
positive — i.e. the stronger half needs shorting. Proposed adaptation: names
with ≥2 distinct positive-scored headlines (Alpha Vantage/Massive insights)
published after 16:00 ET and before 09:15 ET, not already up >3% pre-market;
buy at 09:45 ET, hold to the next close. Shares F2 with E2 → same correction
family. **LLM scoring caveat:** an LLM scoring historical headlines may
"remember" what happened; historical LLM-scored results are contaminated and
only prospective scoring counts. Priority below E2 because E2's news arm
answers most of the same question more cheaply.

### E4. Opportunistic insider purchase clusters (F3) — priority 3

1. **Source.** Cohen, Malloy, Pomorski, *Decoding Inside Information*, JF 2012
   ([NBER](https://www.nber.org/papers/w16454)). **Established in-sample**:
   opportunistic (non-routine) trades predict returns; value-weighted long-short
   ≈ 82 bps/month (as reported); routine trades ≈ 0. Post-publication and
   long-only-buy-only performance: **mixed / not verified**.
2. **Mechanism.** Insiders buying outside their habitual calendar pattern trade
   on information; the other side is any seller at that price.
3. **Distinct.** New information source (filings), not price or accounting
   fundamentals; the rejected fundamentals ranker (ledger 19) did not use
   insider data.
4. **Universe.** Point-in-time EDGAR Form 4 (free; acceptance datetime is
   public-availability time). Open-market purchases only (transaction code
   "P"), excluding 10b5-1-flagged plans, option exercises, grants.
5. **Rule.** Routine insider = traded in the same calendar month in each of the
   prior 3 years (CMP definition). Cluster = ≥2 distinct opportunistic insiders
   buying within 10 trading days, total ≥ $100k. Trigger time = acceptance
   time of the filing that completes the cluster.
6-8. **Entry** next session open after trigger (or +30 min if accepted during
   market hours); **exit** after 20 sessions or a 2σ₂₀ stop; overnight allowed.
9. **Parameters** (experimental): cluster ≥2, window 10d, ≥$100k.
10. Long-only natively (buys). Leverage: no.
11-12. Long-short effect as reported; **long-only buy-cluster effect unknown**;
   break-even ≈ round-trip cost in the traded names (small caps: 20-60 bps).
13. Decay: widely known since 2012; concentrated in small, illiquid names.
14. Data: SEC EDGAR Form 4 XML (free) or SEC's quarterly *Insider Transactions
   Data Sets* (free bulk). Parser required (the main cost).
15. Benchmark: SPY and size-matched random names on the same dates (placebo);
   falsifier: 20-day net excess CI includes 0 or placebo matches.
16. Frequency: likely hundreds of clusters/year across US stocks (to measure).
17. Cheapest test: parse 2016-2025 bulk data sets, event study at 5/10/20 days.

### E5. Turn-of-month index exposure (F4) — priority 5

McConnell & Xu, *Equity Returns at the Turn of the Month*, FAJ 2008; mechanism
from Etula, Rinne, Suominen, Vaittinen, *Dash for Cash*, RFS 2020 (institutional
liquidity needs). **Established historically; mixed recently.** Rule: hold SPY
(and, aggressive track, SSO/SPXL) from the close of the last trading day of the
month through the close of trading day +3; flat otherwise. **Relation to ledger
42:** that rejected overlays on the index (defensive leg, vol targeting,
electoral calendar) for not beating SPY on *return*. Out of the market ~80% of
days, TOM will not beat buy-and-hold on total return; the honest question is
return per unit of exposure and whether a leveraged TOM sleeve beats 1x
buy-and-hold at equal drawdown. Power is low (12 events/year): use the local
SPY daily history (back to the 1990s) for the historical test; paper adds
little. Low priority, cheap.

### E6. Execution-quality program (F5) — priority 2 (enables everything)

Not a return hypothesis. Measure, per instrument class (SPY/QQQ, leveraged ETFs,
large caps, small caps): marketable limit vs midpoint-peg-style limit vs market;
fill rate, time to fill, effective spread vs SIP NBBO at decision time,
adverse selection (5-min post-fill drift). Ledger 35's tail (median 0.88 vs
mean 10.87 bps) says the cost problem is the tail: cap resting time, never let
a stale order fill hours later. Output: a per-class cost table replacing the
single 21.6 bps baseline **in addition to** (never instead of) the baseline.

### Deferred

- **Customer-supplier momentum** (Cohen & Frazzini, JF 2008,
  [doi](https://doi.org/10.1111/j.1540-6261.2008.01379.x)): **established**
  in-sample, but needs point-in-time customer links (10-K "major customer"
  disclosures; Compustat segments are paid). Monthly horizon puts it back in
  the low-power regime. Revisit only if E4's filing parser makes 10-K text cheap.
- **Index-deletion rebound**: needs historical index membership (not free from
  S&P); Wikipedia change tables are not authoritative. Speculative.
- **Overnight-return decomposition** (Lou, Polk, Skouras, JFE 2019): check for
  free inside E1's dataset (close→open vs open→close for SPY); a daily
  overnight-only hold costs two round trips a day, so only viable at ~1 bp.

---

## 3. The learning loop

**Before acting, record** (every trade AND every eligible skipped opportunity):
strategy id + version hash; source publication time and **our receipt time**;
instrument; event class; market state (regime, VIX, session minute, spread,
RVOL); the preregistered expectation (expected return if the strategy has a
calibrated estimate, else an explicit *uncalibrated* score); planned entry,
exit, max hold, risk (stop distance, $ at risk); reason if skipped (capital,
limits, data missing).

**After:** order sent/ack/fill timestamps, fill price vs decision-time NBBO
mid, spread paid, slippage, partial/unfilled, MFE/MAE, exit reason, net P&L,
benchmark-relative P&L (SPY over the identical window), missing-data flags.

**Diagnoses — each needs an aggregate test, never one trade:**

| Suspected problem | Aggregate evidence that would support it |
|---|---|
| Invalid thesis | Signal-day outcomes ≈ placebo/random-day outcomes over ≥ the preregistered sample |
| Valid bet that lost | Outcome distribution matches the historical conditional distribution; loss within the expected band |
| Entering too late | Return from signal time to fill is systematically positive (the move happened before us); compare decision-time vs fill-time counterfactuals |
| Poor instrument choice | Same signal, same days: SPY vs leveraged ETF vs stock — the instrument ranking is stable across time |
| Execution failure | Effective spread / slippage above the class's measured table; fill-rate collapse |
| Exits miss the effect | MFE distribution shows the gain is realized before the exit; fixed-horizon counterfactuals beat the actual exit |
| Oversizing / correlation | Daily P&L variance ≫ sum of per-trade variances (co-movement); drawdowns cluster on market days |
| Changed environment | Rolling (not cumulative) performance breaks against a pre-registered regime split, confirmed by a block-permutation placebo |
| Data error | Outcome outliers coincide with missing-data or stale-quote flags |

**Cadence.** Weekly: operations only (data/execution errors fixed, no rule
changes). Monthly: research review; at most **one** change per strategy, which
becomes a new version with its own preregistration. Quarterly: promotion /
retirement against the criteria in §8.

**Reference vs challengers.** The reference version never changes; challengers
run beside it on the same signals. Every adaptation consumes a degree of
freedom and joins its family's multiple-testing count.

**Evaluating the adaptive policy.** Report the *policy as actually run*
(the chronological sequence of versions, each judged only on data after it was
adopted) — never the hindsight-best version. Skipped opportunities are scored
counterfactually but capped by capital actually available (no pretending all
skipped trades could have filled at once).

**Calibration.** Where a strategy outputs probabilities, track reliability
curves and Brier score, and use the existing conformal machinery to abstain;
report abstention rate beside hit rate. Class imbalance: evaluate against the
base rate of positive outcomes for that event class.

**ML/bandits.** Not yet justified: with ~250 index decisions/year and a few
hundred events, a contextual bandit cannot learn more than a 2-3 parameter
threshold rule faster. Revisit once a strategy has ≥1,000 logged decisions and a
simple baseline to beat.

---

## 4. Paper program: three tracks (limits are research choices)

Simulated capital per track: **$2,000** (realistic) and a **$15,000** mirror
(feasibility). Whole-share reality matters: at $2k, SPY (~$768) is 2 shares; the
$2k track should prefer fractional-eligible instruments or lower-priced ETFs
(e.g. SPLG) and report the rounding drag explicitly. Settlement: $2k cash can
be deployed once per session (T+1).

- **Reference.** Current APEX top-10 unchanged + E1 unleveraged SPY rule once
  preregistered. Fixed sizing. Purpose: clean comparisons.
- **Exploration.** E2 arms, E4, E5 at small fixed size (≤20% of track per
  position, ≤5 concurrent names, ≤40% in one theme/sector).
- **Aggressive.** E1 on 2x/3x ETFs (QLD/TQQQ, SSO/SPXL) with the **same
  signals** run on the 1x ETF in parallel (the unleveraged counterpart), sized
  both at equal capital and at equal underlying exposure. E2 at top-5
  concentration. Max 100% of track in one position intraday; **no leveraged
  holding overnight in v1**.

Loss limits (per track): −3% day → stop new entries that day; −8% week →
pause track to next review; −25% from peak → retire the version, write up.
No averaging down; one re-entry per name per day only if preregistered.
Halted instrument / failed end-of-day liquidation: next-open market exit,
logged as an execution failure. Promotion/retirement: §8.

**Attribution of the aggressive track:** decompose its result into (1x signal
return) × leverage + concentration + financing/decay + execution. If the 1x
counterpart has no edge, the aggressive result is leverage on noise, whatever
its P&L. Monte Carlo (stationary block bootstrap of *daily track P&L*, which
preserves cross-position and serial dependence) → expected log growth, median
and 5th-percentile drawdown, longest losing streak, probability of hitting
−25%.

**Leveraged ETFs.** Actual SIP history from 2016 for SSO/SPXL/QLD/TQQQ
(verified available). Expense ratios and swap financing are already inside the
fund's price history: do **not** subtract them again. Spreads from SIP quotes.
No synthetic "3 × underlying" intraday returns.

---

## 5. Research watchlist framework (no tickers this pass)

I did not browse current primary sources for individual companies in this
pass, so no current ticker calls. The framework:

| Layer | Question | Example |
|---|---|---|
| Long-term industry | Is demand growing? | AI compute, grid/utilities, defense |
| Short-horizon catalyst | Is there a dated, observable event? | FDA dates (biotech), contract awards (defense/industrials), OPEC/inventory data (energy), guidance (tech) |
| Execution | Can it be traded cheaply? | spread < 10 bps, $ volume > $20M/day |
| Validated signal | Does a tested rule say act? | none validated yet |

A name enters the paper watchlist only with all four stated: catalyst + date,
what is priced in (implied move from options data), trigger condition,
invalidation, expiry, and financing/dilution risk. The Market tab's sector
heatmap and the screener feed candidates; they are not signals.

---

## 6. Data and APIs

| Source | Status | Enables | Timing / point-in-time | Limits |
|---|---|---|---|---|
| **Alpaca SIP 1-min bars + NBBO quotes (2016+)** | verified free today | E1, E2, E6 | consolidated, timestamped | ~200 req/min; large pulls take days |
| Alpaca news (Benzinga) history | available; depth to verify | E2/E3 news arms | `created_at` vs `updated_at`: use created | revised text ≠ original text |
| SEC EDGAR Form 4 / Insider Transactions Data Sets | free | E4 | acceptance datetime = public time | parser needed |
| Alpaca / Massive corporate actions | free | all backtests | point-in-time splits/dividends | verify coverage |
| Delisted-symbol bars | Massive (2y) verified; Alpaca delisted coverage **unverified** | E2 survivorship | — | check before E2 |
| FINRA daily short-sale volume | free | none yet | daily | **is not short interest** |
| FINRA short interest | free, twice monthly | future | publication lag ~1 week | — |
| FRED/ALFRED + BLS/BEA release calendars | free | event days in E1 | use vintages, not revised series | — |
| Historical options data | **not free** | options-informed tests | — | collect prospectively from Webull (started 2026-09-20) |
| Historical index membership | **not free** (S&P) | index-deletion idea | — | deferred |

**Paid-data hurdle.** $X/yr of data on allocation A requires X/A of extra
return just to break even: a $348/yr feed needs +17.4%/yr on $2k, +2.3%/yr on
$15k. A one-time research purchase (e.g. a month of a paid historical feed to
run one decisive test) is judged differently from a recurring subscription.
Recommendation: **no paid data now**; Alpaca SIP covers the priority tests.

Do not equate: short-sale volume with short interest; options volume with
customer buying; open interest with dealer inventory; a revised article with
the text available at the time; an index deletion with a delisting; a revised
macro series with the real-time vintage.

---

## 7. Ranked next actions and 30/60/90

1. **E1 historical test (SPY/QQQ, 2016-2026 SIP).** Answers: does late-session
   continuation survive post-publication, long-only, at realistic cost? ~1-2
   days, $0. Decision: CI excludes 0 net at measured cost → paper (reference +
   aggressive); else reject and stop F1. Outranks everything: decisive, free,
   daily-power.
2. **E6 cost table from SIP quotes + paper execution tests.** Answers: what does
   each instrument class really cost? Needed to judge 1, 3, 4. ~2 days, $0.
3. **E2 with news ablation.** Answers: does unusual volume and/or fresh news
   select continuation? Data pull ~1 week of wall-clock, $0. Decision per arm vs
   placebo, Holm.
4. **E4 insider clusters.** Answers: does a free filing feed carry a long-only
   20-day edge after 2012? Parser ~3-5 days. Event study on 2016-2025.
5. **Learning-loop logging schema** in the paper runner (decision-time
   expectation, receipt times, MFE/MAE, skipped opportunities). Makes every
   future paper month count.

**30 days:** preregister and run E1 and E6; ship logging; start prospective
news-receipt timestamps. **60:** E2 historical test; E4 parser + test; any E1
survivor enters the paper tracks. **90:** first prospective readouts — useful
for execution and fills, **not** for alpha (60 trading days of a 3 bp edge are
noise). Historical tests answer "is there an edge"; paper answers "can we
capture it". Keep ≤3 live experiments at once so outcomes stay attributable.

---

## 8. Graduation to meaningful live capital

A strategy is considered for live capital only when ALL hold:

- Net expectancy positive with a stationary-bootstrap CI excluding 0 on
  held-out history **and** directionally consistent in ≥ the preregistered
  prospective paper window, at measured instrument costs **and** at 2× those
  costs.
- Counted in **independent days/events**, not trades.
- Profits not concentrated: result survives removing the best 5% of days.
- Beats its placebo and SPY on an exposure-adjusted basis.
- Paper fills credible: realized slippage within the cost table; fill rate
  within 10 points of the model.
- Drawdown and losing streaks inside the Monte Carlo band.
- The adaptive process is stable: the as-run policy, not a hindsight version,
  meets the bar.
- Data costs affordable at the intended allocation.

Uncertain but not failed strategies (positive point estimate, CI spanning 0,
execution credible) **stay in paper** and keep accumulating; they are not
discarded and not promoted. Paper success is necessary, never sufficient:
live fills, taxes and behaviour will differ.
