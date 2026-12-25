# FUTURE_DATA_GAPS.md

Evidence file for whether JARVIS ever needs to buy more data.

**Standing rule: do not buy data because it exists.** A purchase requires all of
the following to be filled in with real evidence from real research:

1. Which specific strategy needs it, and what it cannot do without it.
2. Why free sources (SEC, news providers, Tiingo) are genuinely inadequate —
   not merely less convenient.
3. How often the gap actually occurs, measured.
4. The exact dataset required, not the vendor's whole catalogue.
5. Whether it can be backtested **point-in-time**. A dataset without history
   as-known-at-the-time cannot validate a strategy and is worth far less.
6. Cost.
7. Expected incremental research value, argued against the null of no purchase.

Until a row below has sections 1–7 populated from actual work, the answer is no.

---

## Known gaps

### Congressional / political trading disclosures
- **Status:** no data. Not available free in structured, timely form.
- **Would serve:** event-driven strategies around policy-sensitive names.
- **Free substitute:** none of comparable timeliness.
- **Point-in-time backtestable?** Disclosure lag is long and variable; the
  as-known-at-the-time series is the only honest basis, and vendors often
  publish restated histories.
- **Evidence collected:** *none yet.*

### Government contract awards
- **Status:** partial. SAM.gov and USAspending publish awards; not integrated.
- **Would serve:** defence, aerospace, infrastructure catalyst strategies.
- **Free substitute:** yes — the primary sources are public. This is an
  integration cost, not a data purchase.
- **Evidence collected:** *none yet.*

### Lobbying disclosures
- **Status:** no data. Senate/House disclosures are public but unstructured.
- **Would serve:** slow-horizon policy exposure mapping.
- **Free substitute:** primary filings, with parsing work.
- **Evidence collected:** *none yet.*

### Dark pool / off-exchange volume
- **Status:** no data. FINRA ATS data is delayed and aggregated.
- **Would serve:** liquidity and institutional-flow features.
- **Concern:** at a consumer brokerage with retail-size orders, it is unclear
  this changes any decision JARVIS can act on.
- **Evidence collected:** *none yet.*

### Institutional ownership aggregation
- **Status:** partial. 13F is free via SEC but quarterly and heavily delayed.
- **Would serve:** ownership-change context, never live activity.
- **Free substitute:** SEC 13F directly.
- **Evidence collected:** *none yet.*

### Analyst estimate revisions (depth and dispersion)
- **Status:** partial. Finnhub provides some recommendation data on free tier.
- **Would serve:** fundamental-acceleration and revision-momentum strategies —
  a genuinely well-documented effect, so this is the **most likely** gap to
  become real.
- **Free substitute:** Finnhub recommendation trends; depth is limited and
  point-in-time history is the binding problem.
- **Evidence collected:** *none yet — evaluate after Phase 7 fundamental work.*

### Intraday consolidated tape / depth history
- **Status:** no data. Robinhood gives live price book but no history of it.
- **Would serve:** microstructure features, realistic fill modelling.
- **Concern:** horizons this serves are largely blocked by PDT anyway.
- **Evidence collected:** *none yet.*

### Delisted-security price history — ANSWERED 2026-09-02
- **Status:** **Tiingo retains delisted history. No purchase needed for prices.**
  TWTR and ATVI are fully retrievable with correct endDates.
- **Residual gap — a ticker-change map, not a price feed.** Bankruptcies are
  renamed (SIVB→SIVBQ, FRC→FRCB); the original ticker 404s. The renamed shells
  report an endDate of today, so endDate does not identify delisting. Pre-2010
  failures (LEHMQ, ENRNQ) have metadata but no price history.
- **What is actually needed:** a historical ticker-change and index-constituent
  map, so a point-in-time universe can be built from symbols as they were then.
  This is a *reference* dataset, not a market-data subscription, and is the
  cheapest real improvement available.
- **Evidence collected:** verified 2026-09-02, see DATA_CATALOG.md and D-013.

---

## Quiver — explicitly deferred

Not purchased. The `AlternativeDataProvider` protocol exists so it could be
added cleanly, and is implemented by nothing.

Before it is reconsidered, this file must show a strategy that failed or was
weakened **specifically** for want of a dataset Quiver provides, with the gap
frequency measured and point-in-time backtestability confirmed.

---

## What to fix before buying anything

The cheapest real improvements available now, in order:

1. Build a historical ticker-change / constituent map so point-in-time
   universes are constructible. This is the binding survivorship constraint now
   that price retention is confirmed (D-013).
2. Exploit SEC XBRL company facts — 503 us-gaap concepts per company, free, and
   point-in-time by construction. This is the strongest fundamental source in
   the stack and is currently unused.
3. Integrate SEC Form 4 properly, separating open-market purchases from grants.
4. Integrate USAspending/SAM.gov contract awards — free, just work.
5. Measure how often news/SEC coverage actually misses a catalyst that moved a
   held position. Without that measurement, every purchase argument is a guess.

Note: validation found Finnhub entitles recommendation trends, company profile,
and basic financials on the current tier, and SEC provides deep XBRL fundamentals
free. Both findings weaken, rather than strengthen, any case for buying data.


---

## Per-name transaction cost (added 2026-09-05)

**Which strategy needs it.** Any cost-aware portfolio construction — ranking by
expected edge *minus* expected cost rather than by signal alone. This is now the
specific thing standing between the measured research position and a tradeable
one: the gross edge is +16.1bps per five days at p=0.0007 and the flat round
trip is 21.6bps, so the whole question is whether cost can be reduced where the
edge is, and that cannot be asked without per-name costs.

**Why the free sources are inadequate.** The Corwin-Schultz high-low estimator
is what the liquid-universe screen already computes, and it cannot resolve the
differences that matter. Measured across the 10-year panel it reads 28bps for a
name trading $335m a day and 32bps for one trading $8m a day — a 40x liquidity
range compressed into 4bps. Its median absolute error at a 63-day window is
about 27bps and roughly 45% of liquid names estimate to exactly zero, so it is
usable for a coarse screen and useless for pricing a trade.

**What would actually answer it.** Historical bid/ask, or historical NBBO
quotes. Tiingo did not carry either on the plan audited 2026-09-02 (since cancelled).

**Is it backtestable point-in-time.** Yes, if the source carries timestamped
quotes. This is not an unmeasurable quantity, only an unentitled one.

**What NOT to conclude.** The edge is not concentrated in illiquid names — that
was measured and rejected (see `cost_attribution_study` in the ledger). So this
gap is not "the edge is really an illiquidity premium we cannot see"; it is
narrower and more practical, that cost cannot be optimised against without
knowing it per name.
