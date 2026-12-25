# What this project has actually found
> **Qualification added 2026-12-12.** Historical trial counts, account figures and data-cost
> scenarios below are dated. The operator excludes EODHD from the current hurdle. Retain implementation
> costs. See `research_ledger.jsonl` entries 45, 48 and 56. Correcting split look-ahead changed measured
> equal-weight excess versus SPY over 20 sessions from −0.61% to −0.25%. Earlier universe-dependent
> estimates require qualification. No trial was reclassified. See `docs/SYSTEM_MAP.md` for current paths.

A synthesis of `research_ledger.jsonl` (34 entries) and
`hypothesis_registry.jsonl` (12 pre-registered hypotheses), written because a
ledger is a record and not a conclusion.

Everything here is measured on this account, this data and this period. Where a
number is an assumption rather than a measurement it says so.

---

## The one-sentence finding

**The price-derived signal is real, statistically overwhelming, and smaller than
the cost of acting on it.**

Not "we could not find anything". On the ten-year panel, 132 of 174
cross-sectional information coefficients survive Benjamini-Hochberg with
t-statistics reaching 6.66, and the best long-only portfolio built from them
earns a **gross** edge of +16.1bps per five days at p=0.0007. The round trip
costs **21.6bps**, measured from this account's own fills.

The gap is 5.5 basis points. Everything below is detail on that sentence.

---

## The band

The research pipeline was deliberately controlled in both directions before any
of its rejections were trusted. Planting signals of known strength showed it
detects an edge down to **19.3bps per five days** (p=0.0004), and both negative
controls — labels permuted within date, and a random feature — stay silent.

That produces a band with a specific meaning:

```
    0 ────────── 19.3bps ────── 21.6bps ──────────►
      invisible   │   detectable │   tradeable
                  │   but not    │
                  │   tradeable  │
```

Every price-derived family tested lands in the middle strip. They are not noise
— the machinery proves it could see them, and does. They are real associations
too small to pay a spread.

This is the most useful thing the project has established, because it converts
an open-ended search ("is there an edge?") into a bounded one ("is there an edge
larger than 21.6bps?"), and it says where to look next: at the cost, or at
information that is not in the price.

---

## What was tested, and what happened

| # | Family | Result |
|---|---|---|
| 1 | Price-derived ML (early, small panel) | Rejected. AUC 0.560, 86.5% conformal abstention. |
| 2 | Point-in-time fundamentals | Rejected. Net excess −0.04%/month, p=0.90. |
| 3 | Discretionary price-action patterns | Rejected. 7 of 8 significantly *negative* net of costs. |
| 4 | Momentum | Replicated (Mom beta 0.91–1.32) with zero alpha. |
| 5 | Slow moving-average family | Rejected. Alpha −1.01%/yr, CI spans zero, R² 0.86. |
| 6 | 52-week-high proximity | Rejected. Sign replicates at p=0.0005; top decile *underperforms*. |
| 7 | Idiosyncratic volatility | Rejected. Sign replicates; bottom decile underperforms. |
| 8 | Sector-relative strength | Rejected. 7 of 24 cells clear the family-wise bar; best decile p=0.24. |
| 9 | **Multivariate combination** | Rejected. Beat the best single feature; **alpha −5.75%/yr**, CI excludes zero. |

A tenth study asked where the edge *lives* rather than whether it exists:
across five liquidity tiers from $8m to $335m of daily volume the gross edge
is flat and nowhere significant, so it is **not** an illiquidity premium —
the standard explanation for anomalies surviving in papers and dying in
accounts. There is no cheaper corner of the universe holding a tradeable
version of it.

Plus three studies that were not about a family:

- **Regime conditioning.** Twice. On ten years the volatility split *survives*
  Holm correction (calm IC 0.081 vs turbulent 0.033, p=0.020) and the
  block-permutation placebo returns p=0.142. Every permission entry stays
  `PRIOR`.
- **The long-only constraint.** The information sits in the short tail (+29.5%
  and +36.3% alpha on the short leg, p<0.001) — but the decile *spread*, the
  tradeable form, is p=0.32 on the full universe. Untradeable here regardless:
  no shorting on the agentic account.
- **Cost attribution.** The edge is **not** an illiquidity premium. Across five
  liquidity tiers from $8m to $335m of daily volume the gross edge is flat and
  nowhere significant.

**Zero adoptions.**

---

## Post-earnings drift: the tenth family, and it fails differently

The first genuinely new research surface this project has had. Daily price
features are closed, and the standing conclusion is that cost rather than signal
is the binding constraint. PEAD (Bernard & Thomas, 1989) is a different question
and the one documented anomaly whose horizon -- one to sixty days -- sits inside
this system's hold.

It became testable because the broker's earnings calendar turned out to reach
back five years: 130,950 archived report-rows, 84,126 with both estimate and
actual, 38,620 usable events on 459 announcement dates in the liquid universe.

**The control is clean, which is what makes the rejection trustworthy.** Sorting
on price-scaled surprise, the announcement-day move runs monotonically from
-282.9bps in the bottom quintile to +364.6bps in the top. The surprise measure
works and day zero is aligned correctly. What follows rejects the drift, not the
machinery.

**Nine families were significant and too small. This one is large enough to
matter and not distinguishable from noise.** The best case is a 10-day hold of
the top surprise quintile entered at the first executable open: +50.7bps over
SPY, +29.1bps net of the round trip, t=1.66, p=0.096. The best raw p-value
across all ten tests is 0.054. Nothing survives Benjamini-Hochberg.

Four checks kill it independently:

| Check | Result |
|---|---|
| Split-half | +3.1bps (t=0.07) in the first half, +98.5bps (t=2.79) in the second |
| Concentration | 10 of 459 dates carry 78% of the total; without them +11.3bps at t=0.40 |
| Bucket monotonicity | Q1 to Q5: +33.1, +0.7, -37.7, -23.0, +50.7 -- a zigzag, with the worst surprises beating the middle three |
| Random-timing placebo | The same names entered 61 sessions later earn +42.8bps against the +50.7bps "edge" |

The placebo settles it. Roughly 84% of the apparent effect is present on dates
with no relationship to the report, so it is a property of the names -- high-
surprise names in this period were also names that outperformed -- and not of
the event.

---

## Eight methodological findings

These transfer. They are what a second attempt at this should start with rather
than rediscover.

### 1. A significant IC does not imply a tradeable decile

Three families in a row produced a cross-sectional IC surviving correction
beside a decile indistinguishable from zero. An IC measures the *whole* ranking;
a long-only account buys one tail of it. When the two disagree sharply, the
information sits in the middle of the distribution where it cannot be acted on.
Report both, always, and treat the decile as the real one.

### 2. AUC on a "top quintile" target measures dispersion, not direction

Measured directly: `atr_pct` scores 0.643 predicting the top quintile, 0.680
predicting the **bottom**, and 0.716 predicting **either tail**. Volatile names
populate both tails, so a classifier handed a tail-membership target learns
volatility, scores 0.67, and produces a portfolio with a net edge of minus six
basis points. Use a directional target — the cross-sectional percentile rank —
and judge by IC.

This retrospectively reclassifies the project's own first ML result ("AUC
0.560") from *weak* to *uninformative*.

### 3. More data makes ICs more significant and edges no more tradeable

Going from 375k rows to 6.9M raised the strongest IC t-statistic from 4.56 to
6.66 and took the number of tradeable deciles from one to **zero**. The single
survivor on the small panel did not reproduce. That is not noise resolving; it
is the signature of a real association smaller than its cost, and it means a
promising small-sample result should be assumed to be a small-sample result.

### 4. Overlapping returns destroy effective sample size, and long horizons worst

A 252-day forward return computed daily shares 251 of its 252 days with the
next. Ten years is 2,367 dates and **nine** effective observations at an annual
hold, twenty at a half-year hold, against 1,308 at two days. Lengthening the
horizon trades a cost problem for an evidence problem — and on ten years the
evidence problem is the worse of the two. Point estimates reached +25% per
126-day hold with every p-value between 0.14 and 0.34.

### 5. Multiple-testing correction must tighten as trials accumulate

The family-wise threshold has fallen from 0.05 to **0.00417** over twelve
pre-registered hypotheses. Several later results would have looked significant
against the naive 0.05 and do not against the number that accounts for how many
questions have been asked. Pre-registering the *criteria*, not just the
hypothesis, is what makes this bite — two studies passed their first two
criteria and were rejected on the third.

### 5b. The distance between best-of-search and pre-registered is about 20bps

Measured, not argued. The +16.1bps on record is the **best** long-only portfolio
built from the trend family. A pre-registered equal-weight composite of six
features from that same family, declared before the answer was seen, earns
**-4.3bps at t=-0.65** on the same panel at the same horizon -- and all six
features are individually negative at five days, which is short-horizon reversal
rather than a coding error.

Both numbers are honest and they differ by about 20bps. That is the size of the
selection effect inside a single family, and it is larger than the entire gross
edge being claimed. It is also why the deflated-Sharpe and PBO machinery is not
optional bookkeeping: without it, the maximum of a search reads as the
expectation of a strategy.

---

### 6. A placebo catches what correction does not

The regime study is the clean example. The volatility split survives Holm at
p=0.020, with a monotonic ordering and a plausible story everyone already
believes. The block-permutation placebo returns p=0.142: an IC series is
strongly autocorrelated, so *any* contiguous partition produces buckets with
different means. Correction controls for how many questions you asked. The
placebo controls for the structure of the data itself. They are not
substitutes.

### 7. Scrutinise the cost as hard as the signal

The central conclusion is a comparison between two measured numbers — a 16.1bps
gross edge and a 21.6bps round trip — and for most of this project only the
first had been examined. Re-measuring the second found it had silently drifted
to 27.71bps one-way because a single DASH sell rested for 2.9 days before
filling and recorded 515.9bps of "shortfall". That is not execution cost;
implementation shortfall compares a fill against the price when the order was
sent, and over 2.9 days it measures the market's drift.

`ShortfallModel` now refuses an arrival price as a benchmark beyond 300 seconds
of latency, three orders of magnitude above the observed median of 133ms. With
the guard the market-order mean is 10.87bps and the round trip 21.55bps — the
numbers already in use. The constant was right and was one order away from being
wrong, with nothing in place to notice.

A denominator deserves the same suspicion as a numerator, and it rarely gets it.

### 8. A market-neutral t-statistic overstates what a long-only account can verify

The durable part of the PEAD study, and it sharpens a constraint this project
already knew about.

Measured against the same-day reporting cohort, the 10-day drift is **+46.0bps
at t=2.75**, and it survives multiple-testing correction. Measured against SPY it
is a *larger* effect, **+50.7bps, at t=1.66**, and it does not.

Nothing is wrong with either number. Differencing against the cohort removes the
market factor and most of the variance with it. But the neutral portfolio is one
this account cannot hold: it is long-only, so its alternative is the benchmark or
cash, and it carries the market's variance for real. The cleaner statistic
describes a position that does not exist here.

The practical rule: **when a study reports a neutralised t-statistic, ask
whether the account can hold the neutralising leg.** If it cannot, the honest
standard error is the wider one, and an edge that only clears the bar after
neutralisation has not cleared it. The long-only constraint shows up in the
standard error, not only in the mean -- which is a harder version of the same
finding recorded earlier from the decile spread.

---

## The bugs that changed a result

Recorded because each was found by a test or a control rather than by reading,
and each would have produced a confident wrong answer.

| Bug | What it would have caused |
|---|---|
| Returns misaligned by one day against factor dates | Market beta −0.07 on a long-only book, R² 0.010. Near-zero beta makes pure beta look like pure alpha. |
| Raw moving-average *levels* left in the feature set | Ranking by share price, \|t\| of 5–6, read as signal. |
| Purge gap measured in rows not sessions | On 3,000 names per date, a 30-row gap covers a hundredth of a session. Silent leakage. |
| Wilder's ATR seeded as `ewm(adjust=False)` | Incremental and batch feature paths disagreed at 225 of 600 bars — research and live on different numbers. |
| Corwin-Schultz clipped per-estimate | 74.5bps floor at a true spread of zero, against a 100bps screen threshold. Would have excluded the most liquid names in the market. |
| Price floor on split-adjusted prices | AITX passes a $3 floor at $470,000 while trading at $0.0047. |
| Liquid universe built from an alphabetical sample | JNJ, XOM, WMT, PG, CVX absent — not rejected, *absent*. A screen can only reject what it can see. |
| Coverage step at a backfill boundary | 2015 snapshots drawn from a 12% subset; would have reintroduced selection bias into the first year of a 10-year panel. |
| Local `date.today()` against UTC retrieval dates | Event archive reporting −1 days of history, invisible until evening. |
| One fill resting 2.9 days counted as execution cost | The 21.6bps hurdle every rejection is measured against silently becoming 55bps. A single observation moved the mean from 9.97 to 27.41bps. |

| Sector exposure grouped by a field nothing populates | Held positions bucketed as "unknown" while the candidate resolved to "Energy". The limit measured every new energy name as though it were the first. |
| `store or global_store()` where the store defines `__len__` | An empty store is falsy, so a caller's explicit store was silently replaced by the shipped 3,618-symbol one. A test of the no-data path was exercising the full map. |
| Sector limit with no classifier | XLE counted as Energy, XOM as UNKNOWN. Identical oil exposure against two caps; the limit could be doubled without breaching either. |
| Earnings blackout measured in hours | 0.0% of the universe refused. A report after tomorrow's close is 25 hours away and a swing position is held straight through it. |

---

## Limits that enforced nothing

A separate class of defect from the research bugs above, found by asking a
different question: not "is this number right" but "does anything read it".

`config/risk_policy.yaml` carries 53 leaf fields. Twenty-seven had no reader at
the start of this pass; all are now enforced except two that are settled
decisions with tests. A limit written in a policy file, documented in CLAUDE.md
and never consulted is worse than an absent one, because it is budgeted for --
the operator believes the risk is bounded and sizes accordingly.

`scripts/audit_policy_enforcement.py` finds the first mode and only the first.
It walks the AST rather than grepping, because comments and docstrings mention
limits that nothing consults.

Four failure modes, in increasing order of how hard they are to see:

**1. The field has no reader.** `max_sector_pct`, `allow_options`,
`LossLimits.*` and the session blackouts were all in the file from the first
commit with nothing consulting them. Findable by grep, once you think to look.

**2. The reader exists but nothing feeds it.** `block_entry_hours_before_
earnings` got a reader, tests, and a documented rationale -- and `DecisionEngine`
still called `evaluate_entry` without an earnings time, so the check ran on
`None` every time and refused nothing. This is invisible from either side: the
policy file looks enforced, the risk manager's tests pass because they call the
gate directly, and the engine's tests pass because a `None` input is a legal
no-op. Only the seam is wrong. `tests/safety/test_risk_inputs_are_wired.py` now
parses the actual call and asserts every keyword-only risk input is passed; it
found a third instance immediately.

**3. Both sides of a comparison use different classifiers.** The sector limit
was fixed once and was still broken. `sector_of` learned to resolve XOM to
Energy, while the held side of the comparison came from
`portfolio.exposure_by("sector")`, which reads `Position.sector` -- a field the
broker adapter never populates. Every holding grouped under `"unknown"`,
`by_sector.get("Energy")` returned zero every time, and the limit measured each
new energy name as though it were the first. A concentration limit whose two
sides disagree about the buckets cannot accumulate, and it fails silently in the
permissive direction. This is the one that survived a previous fix, which is
what makes it worth naming separately.

**4. The check runs, is fed, and asks the wrong question.** The earnings
blackout was shaped as an hours-before window. Measured against the live broker
calendar on 2026-09-05 it refuses **0.0%** of the 3,618-name liquid universe,
because a report scheduled after tomorrow's close is 25 hours out -- one hour
past the window -- and a position opened on a 2-20 day thesis is carried
straight through it. An hours window answers an intraday question this system
does not ask. Nothing was broken; the check was simply not about the risk it
was named for.

The last two modes are the ones to worry about, because every test passes and
the coverage report is clean. They are only visible by measuring the limit
against real data and asking what it actually refused. Three limits were
measured that way and all three refused nothing.

**What the limits are now measured against.** Enforcement needed three reference
maps, each built offline and read from disk -- a risk limit that needed a
network call or a regression to know whether it was breached would fail exactly
when the data did:

| Map | Built by | What it enables |
|---|---|---|
| 8,826 symbol sectors, 397 SIC industries | already on disk, unread | `max_sector_pct`, `max_industry_pct` |
| 3,618 betas vs SPY, Blume-shrunk | `build_beta_map.py` | `max_portfolio_beta` |
| 2,426 correlation clusters | `build_correlation_clusters.py` | `max_correlation_cluster_pct` |

The clustering is worth a line of its own, because it catches concentration no
sector bucket can express: `AMD`, `AMDG`, `AMDL`, `AMDY` and `AMUU` come back as
one cluster -- one company and four leveraged products on it -- which a sector
limit reads as five Technology names and a diversified book.

**What the measurements cost.** A holding-period earnings check refuses ~0.8%
of the liquid universe off-season and 8-38% during peak reporting season, ~50%
at a 20-day horizon. Feed coverage was verified before trusting the check's
silence: 59.6% of the universe appears in a 31-day peak-season window against a
theoretical ~49%, so an empty September window is real seasonality, not missing
data. Reading the sector map that was already on disk moved the liquid universe
from 0% to 68.8% classified.

**A measurement that changed how much the beta limit can be trusted.** VOO
regresses onto SPY at 0.994 with R-squared 0.999 and TQQQ at 3.17, so the
estimation is sound. But over the 252 sessions to 2026-08-31 the entire
defensive complex -- KO, PG, JNJ, WMT, PEP, XOM, XLU -- shows a *negative* raw
beta with R-squared near zero. That is a narrow-breadth regime, not an error: a
small high-beta cohort drove the index and defensives moved against it, and
those betas will not persist. The error therefore runs in the benign direction.
A defensive book reads as less market-exposed than it will behave, so the cap
under-binds where the real risk is lowest, while the high-beta names it exists
to catch are precisely estimated. Loose on staples, tight on 3x funds.

---

## What is left

Not price features on daily bars. That space is closed, including its
multivariate form; there is no remaining version of "combine the price features"
that has not been tried.

1. **Events.** The archive needs 365 days of point-in-time depth before a news
   strategy can be statistically approved. A calendar constraint, and it only
   accrues while the scheduler runs.
2. **Per-name transaction cost.** The binding constraint is 5.5bps. Optimising
   against it needs historical bid/ask, which this plan does not carry. See
   `FUTURE_DATA_GAPS.md`.

   **Tested and closed for the OHLC route.** Corwin-Schultz recovers effective
   spread from high-low ranges, so this looked like a gap that did not need
   quoted data. A panel was built: 433,603 symbol-months across 3,618 names,
   2010 to 2026. The estimator's *scale* is right -- its universe mean of
   21.5bps lands within a basis point of this account's measured 21.6bps round
   trip, and it orders the expensive tail sensibly.

   Its *resolution* is not. **43.4% of monthly estimates clip to exactly zero**,
   and a quarter of names have a zero median over the last year. Zero is a floor,
   not a measurement: the estimator cannot separate a 1bp name from a 5bp one,
   and the gap to be closed is 5.5bps. An instrument whose resolution is worse
   than the quantity being optimised cannot optimise it, and the blind region is
   exactly the cheap quartile a cost screen would select from.

   So the claim above survives, for a sharper reason than it gave: not that
   spread cannot be estimated from bars, but that the estimate is unusable
   precisely where the decision gets made. `scripts/calibrate_spread_estimator.py`
   measures how far off it is against live quotes, and refuses to run outside
   regular hours -- a closed book quoted AAPL 300.00/320.10, 6.5% wide, which
   would have produced a confident wrong answer.

   The one concrete lead here is **limit orders**, and it currently points the
   wrong way. Measured on this account they cost 71.81bps against the market
   orders' 10.87 — on six fills, which is far too few to believe, and the
   opposite of the usual assumption that limits reduce cost. Since cost
   reduction is the only remaining route to closing the gap, this is worth
   measuring properly before any strategy is designed around it.
3. **A short leg.** The information is in the tail this account cannot trade.
   The decile spread is not significant on the full universe, so this is a weak
   lead rather than a strong one.
4. **Account size.** A 10% net alpha on $1,500 is $152 a year. This dominates
   every technical question above, and no amount of research changes it.

---

## What would falsify all of this

Stated plainly, because a research programme that cannot say what would change
its mind is not one.

- A price-derived family with a **decile** edge above 21.6bps net *and* a factor
  alpha whose interval excludes zero, on the ten-year panel. Ten families have
  been tested; nothing forbids an eleventh from working.
- A cost structure below roughly 16bps round trip, which would move the whole
  measured band into tradeable territory without any new signal at all.
- A materially longer history. Everything here is ten years and three or four
  regimes; the horizon and regime questions are both limited by that and not by
  method.
