# H-ac7f073b6c: APEX top-10 under triple-barrier exits

**Status: PRE_REGISTERED as H-ac7f073b6c at 2026-09-23T20:48:02Z**, operator
approved. The binding text is the `prediction` field of that registry line;
this document explains it. Nothing had been run when it was registered.

## Why this test, and why the prior is low

The paper book trades APEX's top 10. The paper record needs ~30 closed trades
(months) before it can say anything. History can say it in days, on the exact
selection rule being traded.

**The prior is low, and the draft says so up front.** H-9f2d9e917d
("point-in-time fundamental features rank US equities well enough to beat SPY
over one month") is TESTED_REJECTED, and APEX conviction is mostly built from
those same fundamentals. H-b815f5ff88 (SUPPORTED) found the universe's
shortfall against SPY is a size effect, so a long-only book of this universe
starts behind SPY for a reason unrelated to selection. What is different here,
and is the only reason to spend a trial on it:

1. The selection rule is APEX's fixed composite, not a fitted ranker.
2. Exits are the triple barrier the paper book uses (2-sigma stop, 2R target,
   20-session time stop), not a fixed one-month hold.
3. Selection is the top 10 only, after the paper book's own exclusions.

If the fundamentals ranker did not beat SPY, the expected result here is that
this does not either. A rejection is the likely and useful outcome: it says the
paper book is measuring a rule with no edge, which is worth knowing now.

## Statement

The APEX top-10 selection rule, applied at each month end to the point-in-time
fundamentals panel and exited by the paper book's triple barrier, produces a
mean net return per trade above SPY over the same holding window, long-only,
after costs.

## Prediction and falsifiers (binding once registered)

Positive mean net excess return over SPY per trade, with a stationary-bootstrap
95% CI excluding zero, on the HELD-OUT period only.

**Rejected if ANY of:**

- the held-out CI of mean net excess return includes zero;
- held-out mean net excess is below +5 bps per trade;
- fewer than 150 held-out trades;
- the placebo does as well: 10 names drawn at random from the same eligible
  universe on the same dates, with the same barrier rules applied to their
  own volatility, 1,000 draws. Rejected if the APEX excess is not above the
  placebo's 95th percentile;
- it fails the benchmark ladder: it must beat SPY AND the equal-weighted
  eligible universe. Beating only the universe is the size effect again;
- the held-out sign disagrees with the development-period sign.

## Design

| Item | Specification |
|---|---|
| Data | `data/panels/fundamental_panel.parquet`: 127 month-end dates, 2016-01-29 to 2026-07-31, 2,399 symbols, gated on `filed` |
| Prices | Split-adjusted daily bars from the bar store, for barrier paths |
| Scorer | `jarvis.apex.scan.score_row` exactly as deployed, weights frozen at commit `9ae0f2e` |
| Selection | Top 10 by conviction per date, among names scored at >=60% coverage |
| Entry | Next session's open after the month-end date (the ranking is not tradeable at the close it uses) |
| Exit | First of: stop at 2 sigma of 20-session vol (3-35% clamp), target at 2x stop distance, 20 sessions |
| Costs | 21.6 bps round trip, charged on every trade |
| Split | Development 2016-01 to 2022-12 (reported, not tuned on); embargo 1 month; **held-out 2023-02 to 2026-07, read once** |
| Bootstrap | Stationary, block-aware; concurrent trades share market exposure |
| Multiple testing | One configuration, no parameter search. Counts as trial #21 against the project's tally. Any variant run later is a new registration with Holm correction across the family |

## Known limitations, recorded before the result

- **No options dimension historically.** IV data only begins 2026-09-20, so
  historical conviction is scored on five dimensions and shrunk toward
  neutral, as `score_row` already does for names without an option surface.
  The deployed book uses six for some names.
- **No historical share-count guard.** The Finnhub cross-check is current-only.
  Multi-class names (IBKR, KNTK, EE) will contaminate some historical top
  ranks. They are NOT removed using today's knowledge, because that is
  look-ahead. The contamination is reported as a count instead.
- **FX.** The historical panel has no `fx_converted` column, so foreign filers
  take the safe path and their market-cap ratios are discarded.
- **Survivorship.** Whether the panel's 2,399 symbols include names later
  delisted must be verified BEFORE the run. If they do not, the result is
  biased upward, and that is stated with it.
- **Design look-ahead.** APEX's weights were chosen in 2026 by someone who knew
  2016-2026 broadly. The held-out window limits but does not remove this.

## Registry line to append on approval

    {"statement": "The APEX top-10 selection rule, applied monthly to point-in-time fundamentals and exited by the paper book's triple barrier, beats SPY per trade net of 21.6bps, long-only.", "feature_family": "apex_conviction_triple_barrier", "universe": "fundamental_panel_2399", "horizon": "triple barrier, max 20 sessions", "prediction": "See docs/prereg/DRAFT_apex_topn_triple_barrier.md, section 'Prediction and falsifiers', frozen at registration.", "success_criteria": {"min_trades_heldout": 150, "min_net_excess_bps": 5, "bootstrap": "stationary 95% CI excludes zero", "placebo": "random 10 from eligible universe, same dates and barriers, 1000 draws; must exceed 95th pct", "benchmark_ladder": ["SPY", "equal-weight eligible universe"], "round_trip_bps": 21.6, "heldout": "2023-02..2026-07, read once", "sign_agreement": "dev and held-out signs must agree", "trial_number": 21}}
