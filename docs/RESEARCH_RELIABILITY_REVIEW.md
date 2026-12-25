# Research reliability review | 2026-12-15

Scope: historical data, backtest mechanics, statistics, fundamentals traps and research direction.
Execution, risk, broker, scheduler, paper runners and the dashboard belong to another agent; nothing
here touches them. No broker contact, no order, no release, no restart, no edit to `.env`,
`config/risk_policy.yaml`, `research_ledger.jsonl`, `strategy_registry.yaml` or any registration.
Two provider reads: one EODHD request each for `BNKU` and `BNKU_old` (2024-07 to 2025-03), and
EODHD's delisted-symbol list. One web search for BMO's redemption notice.

**Bottom line.** The data had real defects, now located and guarded. Fixing them does not change
any conclusion: the trend family that came closest still shows negative six-factor alpha under
every repair and assumption tried. What the rejections establish is **no edge larger than about
4%/yr for 33-year SPY timing tests and about 6%/yr of alpha for 10-year stock-panel tests** (13%/yr
on the 2.4-year panel), at the registry bar; not "no edge" (§11). An edge below that floor could not be found, and
would be worth tens of dollars a year if it existed. The most valuable research is now decision
support for the real account, not more signal search.

---

## 1. Prioritized checklist and status

| # | Item | Status |
|---|---|---|
| 1 | BNKU missing prices block both swing attribution studies | **Fixed.** Ticker reuse, resolved from dated evidence, registered |
| 2 | Same fault across the universe | **Measured** (`scripts/audit_bar_integrity.py`); guarded in backtest and labels |
| 3 | Panel labels splice across gaps (positional shift) | **Fixed for future builds** (`build_labels(sessions=)`); saved panels not rebuilt |
| 4 | Delisted labels valued at 30% recovery | **Measured**: fake −70% on 3,238 labels; bounded in the backtest |
| 5 | Verify Codex's swing book and factor model | **Verified**, with three defects fixed (below) |
| 6 | Swing panel built on the split-biased universe (A72) | **Measured** for the 2.4-year panel too; runtime filter added |
| 7 | Deflated Sharpe counts repeated rows (A96) | **Fixed** (effective n) |
| 8 | Share-class mismatch inflates APEX conviction | **Fixed** for verified names; guard runs before ranking |
| 9 | Power: rejected vs underpowered | **Assessed** (§4) |
| 10 | Feasibility at $175 / $500 / $1,000 / $2,000 | **Computed** (§6) |
| 11 | Rebuild the 10-year panel under the rebuilt universe and gap-aware labels | **Done** 2026-12-15: `swing_panel_10y_v3.parquet` (§10, §11; v2 superseded by the dollar-volume fix); old panel kept unchanged |

---

## 2. Historical data integrity

### BNKU: ticker reuse, not a provider gap

| Evidence | Source, as of |
|---|---|
| BMO redeemed BNKU, BNKD, NRGU, NRGD; call settlement **2024-07-25**; delisted from NYSE Arca before that open; redemption = average indicative value over a five-day measurement period | [BMO notice, 2024-07-08](https://newsroom.bmo.com/2024-07-08-BMO-Announces-Redemption-of-Four-Exchange-Traded-Notes-ETNs) |
| EODHD lists the called series as `BNKU_old` (ISIN US0636798235, CUSIP 063679823); last real trade 2024-07-24 close **36.13**, then zero-volume forward-fills at 36.13 | EODHD, read 2026-12-15 |
| A different note trades as `BNKU` from **2025-02-20** (open 25.11, volume 1,500 vs ~180,000 before) | EODHD and local file |
| Local `BNKU.parquet` holds both securities in one file, a 211-day hole between them | `data/historical/daily/BNKU.parquet` |

Consequence in the saved `swing_panel.parquet`: BNKU's labels from 2024-06-25 to 2024-07-24 were
labelled `normal` with returns of **−30% to −59%**, all of it the price gap between two securities.
The 2024-07-24 row's entry price (25.11) belongs to the 2025 note.

The exact redemption amount is not in the notice and is **UNKNOWN**. The registry uses the last
traded close as a stated proxy, and the backtest reports which closes used it.

### Universe-wide scan (`scripts/audit_bar_integrity.py`, local files only)

| | 2.4-year panel (2024-04-01..2026-09-02) | 10-year panel (2016-03-31..2026-09-02) |
|---|---|---|
| Symbols | 4,407 | 5,719 |
| Session gaps / symbols with a gap | 307 / 169 | 6,642 / 663 |
| Gaps of 5+ sessions | 58 | 1,074 |
| 20-day labels crossing a gap | 2,748 | 4,830 (2,897 with a label) |
| Suspected identity changes | 13 (incl. BNKU, BNKD, NRGU, NRGD) | 96 |
| Zero-volume placeholder runs (rows inside the panel) | 199 | 9,328 (1,997) |
| Unexplained >50% close-to-close moves (on panel rows) | 2,812 | 25,124 (2,866) |
| Files ending before panel end | 132 | 556 |

Three distinct faults, each with a different fix:

1. **Ticker reuse after a gap.** The four BMO notes, CLBR, LTM, DGXX, AVGG, VOLT and others.
   Resolve each from dated evidence before registering it; the scan only nominates.
2. **Vendor placeholders after a delisting.** NWLI (499.98), DCPH (25.59), EVBG (35.00), IBTX
   (60.67) and TWOUQ (0.27) carry flat zero-volume bars to the data end, so the panel builder
   treats them as still listed. 34 placeholder runs resume on 2026-02-06 alone. These rows are
   not trades.
3. **Vendor-wide missing days.** 2026-03-20 is missing for 40 symbols, 2026-03-13 for 37,
   2026-09-03 for 90. One-session gaps account for 231 of 307 gaps in the 2.4-year panel.
   Repairable with one EODHD bulk-day request per date. **Not done**: it would write into the
   shared bar store, which is the operator's call.

Jumps are mostly penny stocks and reverse splits that are not recorded. 2,866 fall on 10-year panel
rows. They have not been reconciled. A74 (SNWV, +149,900%) is one of them.

### Delisting convention in the panels

`PanelConfig.delisting_recovery = 0.30` values every name that stops trading at 30% of its last
close. On the 10-year panel: **3,238** 20-day labels across 173 symbols average **−70.0%** under
that rule and **−0.08%** at their last traded price. A takeover's last price is close to its cash
terms, so in a liquid universe most of these are takeovers, and the convention charges each one
a fictitious 70% loss. That lowers the universe average. Universe-relative statistics ("top decile
beats the universe") are flattered, and "share of names beating SPY" (44.9% on this panel) is
understated. In the swing book the terminal recovery is now an explicit, reported bound (§3). The
panel parameter is unchanged so that old runs still reproduce.

---

## 3. Backtest mechanics: Codex's swing book, verified and repaired

**Verified correct** (by hand and against the existing tests, all still passing):
- the signal at close t enters at the open of t+1 and exits at the open of t+1+h, matching the
  panel labels;
- h separately funded sleeves; fixed shares within a cohort (no hidden rebalancing);
- costs on actual traded notional for both legs;
- dividends converted to adjusted-share units, credited on the ex-date, with no entitlement on the
  entry morning;
- cash never levered;
- holdings priced after they leave the ranking universe;
- NAV is self-financing: each sleeve reinvests only its own proceeds.

**Defects found and fixed** (`jarvis/research/swing_book.py`):

1. *A single hole anywhere stopped the study* (BNKU, then ASBP). There is now an explicit,
   reported `GapPolicy`. The default is still strict.
   - A hole of up to `max_stale` sessions carries the last traded close as the mark, so no return
     is booked until a real price arrives.
   - A missing exit open waits up to that window for the next real open.
   - A held name that stops trading for longer is closed at the last traded close ×
     `terminal_recovery`, credited as cash, and held to the sleeve's exit.
   - No terminal recovery is assumed unless the caller states one.
2. *Placeholder rows were treated as trades.* Zero-volume rows with a flat price equal to the prior
   close are now removed before valuation.
3. *Ticker reuse marked an old holding on a new security's price.* Registered terminal events
   (`jarvis/research/security_events.json`, dated and sourced) end a security on its documented
   last trade, under any policy.
4. *Ranking used the superseded universe (A72).* The 2.4-year `swing_panel.parquet` was also built
   from `liquid_universe_biased_v1`: 72,250 of 1,915,297 rows (3.8%) fail the rebuilt
   point-in-time screen, and 9 rebuilt members are absent from it. `--universe rebuilt` restricts
   ranking to the latest rebuilt snapshot on or before each date. The 9 absent names cannot be
   added without a rebuild.
5. *Cost overstatement, measured not fixed.* Consecutive cohorts in a sleeve share **80.4%** of
   their names (median 83.4%). The book sells and rebuys those at the same open. Charged cost drag
   is 2.7%/yr; actual turnover implies roughly a fifth of that. The script now prints the
   zero-cost (gross) alpha as the upper bound under any cost model.

Remaining mechanics limits: idle cash earns zero (it should earn about the T-bill rate, ~4.7%/yr
on the factor file's RF over this span). Weights are fractional, so this is not a whole-share
account. Terminal close-outs pay the exit cost, which is conservative.

### Result: `above_ma_300_frac`, top 10%, 20 sessions (ledger 28's survivor)

Matched sample 2024-04-02..2026-06-30 (563 sessions; factor file ends 2026-06-30). FF5 + momentum,
RF subtracted, Newey-West lag 5. Each row reruns `scripts/attribute_swing_trend.py` (see §9).

| Universe | Terminal recovery | Net alpha /yr | HAC t | 95% CI /yr (approx.) | Net mean /yr (matched) |
|---|---|---|---|---|---|
| as built | strict | UNASSESSABLE (ASBP 2024-07-03) | | | |
| as built | 1.0 | **−5.33%** | −1.63 | −11.7% to +1.1% | +17.24% |
| as built | 0.3 | **−6.32%** | −1.92 | −12.7% to +0.1% | +16.27% |
| rebuilt | 1.0 | **−4.22%** | −1.28 | −10.7% to +2.2% | +18.41% |
| as built, **zero cost** (upper bound for any cost model) | 1.0 | **−2.64%** gross | −0.81 | | +19.93% gross |

Loadings (as built, recovery 1.0): market 0.80, SMB +0.40, HML +0.16, RMW −0.21, Mom +0.22, all
|t| > 4; R² 0.92. The +17%/yr is exposure available from index and factor funds. All 234 terminal
close-outs (214 unregistered) come from **15 symbols**. Thirteen never trade again (ATRI, BSCO,
AGR, ACCD, ENFN, FNA, COOP, AKRO, AVDL, ALEX, AL, CSGS, AVNS); the other two (BNKU, CLBR)
resume as a different security. They look like cash takeovers and one bond-ETF maturity, but the
deal terms are **UNVERIFIED** here, so they stay unregistered and are bounded instead.

Bucket-neutral variants (`scripts/neutralised_swing_test.py`, top 10% within each bucket,
recovery 1.0, as-built universe). None is significant, and selection among them is uncorrected:

| Variant | Net alpha /yr | HAC t | p (nominal) |
|---|---|---|---|
| raw | −5.33% | −1.63 | 0.10 |
| momentum-neutral (ret_60d quintiles) | −3.46% | −1.02 | 0.31 |
| volatility-neutral (vol_60d quintiles) | −4.43% | −1.30 | 0.19 |
| sector-neutral | −4.91% | −1.47 | 0.14 |

Before these repairs the same configuration gave −4.66% gross and −7.40% net (A77, old close-to-
close method). **Conclusion unchanged: no alpha, in any variant.** This is exploratory and was
selected after other features had been seen, so it carries no confirmatory weight.

---

## 4. Statistics: what was verified, fixed, and what the rejections mean

**Factor attribution (Codex's `factor_model.py` changes): verified.**
- RF is required unless the returns are declared excess.
- The six-factor schema is explicit, and a missing factor raises rather than silently shrinking
  the model.
- The design matrix must have full rank. Dates are aligned with interior and trailing exclusions
  reported.
- The factor file is in decimal units, 1963-07-01..2026-06-30.
- Book returns are close-to-close on the same date labels as the factors. The entry day is
  open-to-close, and the exit day mixes the previous cohort's overnight with the new cohort's
  intraday. Both are economically correct for a daily NAV.

Remaining: inference uses the normal approximation, which is fine at n = 563.

**Newey-West on the daily book.** Overlapping cohorts do not create MA(h) structure in daily NAV
returns the way they do in h-day labels, so a lag-5 Bartlett kernel is adequate for the book. For
h-day *label* means, the lag must be at least h−1. Ledger 28's decile t (2.9) predates that
check; the book attribution supersedes it.

**Deflated Sharpe (A96): fixed.** `deflated_sharpe_ratio` now uses the effective sample size
(initial-positive-sequence estimate, or a stated `effective_n`), capped at the row count. On the
audit's probe, copying each of 40 outcomes 20 times used to move the probability from 0.21 to
0.9999. It now moves to 0.40. `signal_lab/evaluate.py` inherits the fix.

**Not fixed here, still open.**
- A123: effective sample size on a flattened, ticker-sorted panel
  (`scripts/evaluate_fundamental_panel.py`). Use the by-date series.
- A113: bootstrap resampling of individual trades within simultaneous cohorts. Resample whole
  dates.
- A93: development labels reaching into the holdout. Purge by last label date.

**Power: "no edge" versus "not enough evidence".** Ledger 43 measured the detection floor at
**4%/yr** at the registry bar, with power of **1%** for a 1%/yr edge, **14%** at 2%, 45% at 3%
and 96% at 5%. Those figures assume 33.6 years and a 6%/yr tracking error. Panel studies have
neither: measured on the rebuilt panel (§11), the trend book's FF5+Mom residual volatility is
5.1%/yr, so its minimum detectable alpha at 80% power is **4.5%/yr at p<0.05 and 6.3%/yr at the
current registry bar** (27 trials, p<0.00185) on ten years, and **9.2% / 13.0%** on 2.4 years.
Therefore:

| What the record supports | What it does not |
|---|---|
| No family has alpha **≥ ~6%/yr** (10-year panel studies) or **≥ ~13%/yr** (2.4-year ones) at the registry bar; ~4%/yr for 33-year SPY timing tests | That edges of 0.5–5%/yr are absent |
| Trend, momentum and ML deciles are factor exposure: R² 0.92–0.94, alpha ≤ 0 in every variant | That factor exposure is worthless as cheap beta |
| SMA200 on SPY cuts max drawdown −55% → −25% (100th-percentile placebo) | Any return claim for SMA200 |

**Conclusions to reassess** (none reverses, but the arithmetic behind them was wrong):
- Every universe-relative statistic on the saved panels: the delisting convention and gap splices
  bias the comparator. This covers ledger 21, 26, 28, 31, 33, 40 and 43.
- Ledger 40 / 43, "only 45.8% beat SPY": re-measure at last-price recovery, without gap labels,
  on the rebuilt universe.
- Ledger 53 and A97: the insider-cluster sign depends on the split-biased universe.
- Ledger 54, turn of month: the development net CI excluded zero at one cost tier but not the
  baseline tier. Leave it as is; it is a candidate for a pre-registered SPY-only replication,
  not a reopening.

---

## 5. Fundamentals traps

| Trap | State before | State now |
|---|---|---|
| Foreign reporting currency | Guarded by declared currency; FX converted at filing date (ledger 46 closed) | Unchanged; verified the guard runs before the plausibility heuristic |
| ADS ratio | Ledger 47 refuted it as the cause of ADR over-representation (listing counts at unity) | Unchanged; do not re-raise |
| Multi-class / Up-C share count (IBKR 0.258, EE 0.293, KNTK 0.441, measured 2026-09-19) | **Noted after ranking only**: inflated ratios still ranked the name | **Fixed**: `jarvis/apex/share_class.json` (dated, with evidence); `score(share_class_ratio=)` drops E/P, OCF/P and B/M; `scan.score_row` passes it. Names outside the list are unverified, never "verified correct" |
| One-time earnings (LYFT valuation-allowance release) | Plausibility band only | **Open**: needs an operating-income or OCF cross-check before E/P counts |
| Missing components | Excluded below 60% coverage, shrunk toward neutral | Unchanged; verified |
| Restatements (A119) | Fixed for new builds in the earlier pass | Historical panels not rebuilt |

HG is named in the operator's memory as a likely Up-C, but there is no measurement for it, so it
is **not** in the list. Add it only after running `jarvis.apex.sharecount.audit`.

---

## 6. What is executable at $175, $500, $1,000 and $2,000

Rebuilt liquid universe snapshot 2026-09-30: 3,341 passing names, median price $52.36 (10th
percentile $12.66, 90th $220.86). Whole shares are required for a broker stop (CLAUDE.md).

| Capital | Names priced ≤ 10% of capital | ≤ 20% | 5-name book: names that fit one $C/5 slot | Median cash left in a slot by whole-share rounding (p90) |
|---|---|---|---|---|
| $175 | 506 | 1,145 | 1,145 | 19.0% (42.5%) |
| $500 | 1,612 | 2,452 | 2,452 | 13.7% (39.1%) |
| $1,000 | 2,452 | 2,957 | 2,957 | 9.0% (32.0%) |
| $2,000 | 2,957 | 3,235 | 3,235 | 5.3% (22.6%) |

Costs: 10.87 bps per side (ledger 35), plus spread. Commission is zero. Per WHAT_WE_FOUND's
2026-12-12 qualification the operator excludes the EODHD subscription from the hurdle; if it were
counted, it alone would exceed any plausible edge at every size here. A 4%/yr edge, the smallest
provable one, is worth **$7, $20, $40 and $80 a year** at these sizes, before tax at the ordinary
rate on short-term gains.

---

## 7. Highest-value research direction

Ranked by expected value to actual decisions, not by novelty:

1. ~~Rebuild the 10-year panel~~ **Done (§10, §11)**, and ledger 40/43 re-measured on
   `swing_panel_10y_v3` (§11). Remaining: record in the ledger
   (operator action; this review does not write the ledger) that results computed on
   `swing_panel_10y.parquet` used the 0.30 delisting convention and spliced labels.
2. **Decision support for the real account (••••0001, hand-traded).** The money is there, and the
   operator already decides by hand. Useful work: concentration and factor exposure of the
   holdings (the six-factor model now works), drawdown under the SMA200 rule as a pre-registered
   shadow track, tax-lot and wash-sale awareness, and whole-share rebalancing arithmetic. All of it
   is measurable and none needs an edge.
3. **Cheap factor exposure instead of stock picking.** The swing book's +17%/yr is about 0.8
   market, 0.4 size and 0.2 momentum. A question worth registering: does a 1–3 ETF implementation
   of the same loadings, held 12+ months, match the book's gross return net of costs and tax?
   That is cheap beta, not alpha, and should be labelled as such.
4. **One pre-registered, adequately powered confirmatory test** at most, on a hypothesis with an
   economic reason to exist at this size. The best candidate is turn-of-month SPY exposure
   (ledger 54): one instrument, low turnover, no whole-share problem, a mechanism (month-end
   flows). Write the power calculation first. If ten years cannot detect the effect size the
   cost model allows, do not run it.
5. **Data hygiene that pays everywhere.** Backfill vendor-missing days (2026-03-13, 2026-03-20,
   2026-09-03) from EODHD bulk endpoints, resolve the 96 suspected identity changes, and register
   verified takeover terms. Each needs operator consent to write the shared store.

Not recommended: another feature or parameter sweep on the same price panel. Twenty families,
detection floor 4%/yr; another sweep can only add false positives.

---

## 8. Changed files (this pass)

- New: `jarvis/research/bar_integrity.py`, `jarvis/research/security_events.py`,
  `jarvis/research/security_events.json`, `scripts/audit_bar_integrity.py`,
  `jarvis/apex/share_class.json`, `tests/unit/test_bar_integrity.py`,
  `tests/unit/test_share_class_guard.py`, this document.
- Modified, mine: `jarvis/research/swing_panel.py`, `scripts/build_swing_panel.py`,
  `jarvis/research/validation.py`, `tests/unit/test_validation.py`, `jarvis/apex/conviction.py`,
  `jarvis/apex/scan.py`, `jarvis/apex/sharecount.py`.
- Modified on top of Codex's uncommitted work (reviewed, then built on):
  `jarvis/research/swing_book.py`, `scripts/attribute_swing_trend.py`,
  `scripts/neutralised_swing_test.py`. Codex's `jarvis/research/factor_model.py` and
  `tests/unit/test_swing_book.py` were verified and are unchanged.

## 9. Reproduce

```powershell
.\.venv\Scripts\python.exe scripts\audit_bar_integrity.py --panel data\panels\swing_panel.parquet
.\.venv\Scripts\python.exe scripts\audit_bar_integrity.py --panel data\panels\swing_panel_10y.parquet
.\.venv\Scripts\python.exe scripts\attribute_swing_trend.py --feature above_ma_300_frac --horizon 20 --decile 0.10 --max-stale 3 --terminal-recovery 1.0
.\.venv\Scripts\python.exe scripts\attribute_swing_trend.py --feature above_ma_300_frac --horizon 20 --decile 0.10 --max-stale 3 --terminal-recovery 0.3
.\.venv\Scripts\python.exe scripts\attribute_swing_trend.py --feature above_ma_300_frac --horizon 20 --decile 0.10 --max-stale 3 --terminal-recovery 1.0 --universe rebuilt
.\.venv\Scripts\python.exe scripts\neutralised_swing_test.py --feature above_ma_300_frac --horizon 20 --fraction 0.10 --max-stale 3 --terminal-recovery 1.0
```

The audit writes `data/research/bar_integrity/{panel}_findings.csv`, `_summary.json` and
`_gap_label_rows.parquet`.

---

## 10. The 10-year panel rebuild (2026-12-15)

> Superseded for `dollar_volume` and `volume_ratio` by `swing_panel_10y_v3` (§11). Labels and
> price features below are unaffected, so the results in this section stand.

Built by `scripts/build_swing_panel.py --since 2016-03-31 --out swing_panel_10y_v2.parquet` at
commit `95e6090` in about 15 minutes. The old `swing_panel_10y.parquet` is unchanged: it is the
evidence behind earlier ledger entries, and the builder now refuses to overwrite a saved panel.

**What changed in the build**

- Reads the configured data root (`C:\Users\you\jarvis\data`); the worktree's own `data/` is empty.
- Universe: the rebuilt point-in-time `liquid_universe` snapshots, not the split-biased v1 (A72).
- `clean_bars` removes rows after a registered terminal event (1,229 rows) and vendor zero-volume
  forward-fill runs of 3+ bars (62,425 rows) in 439 symbols, before features and labels.
- Labels that cross a missing session are `exit_kind=gap` with no return (3,590 at h=20; all
  3,590 verified to carry no return).
- A delisted name realises its last traded close (`delisting_recovery=1.0`); labels keep
  `exit_kind=delisted`, so a haircut stays a visible downstream choice.
- The data end is SPY's last session (2026-12-14), not the max over the first 200 tickers (A75).
- No 320-bar whole-file minimum (survivorship, A75); features are NaN until their own warm-up.
- Sidecar `swing_panel_10y_v2.manifest.json`: code commit, universe-snapshot digests,
  terminal-event digest, cleaning counts.

Output: 6,768,913 rows, 4,991 symbols, 2,693 dates, 1.9 GB.

**Old vs new on common dates** (to 2026-09-02, h=20; `scripts/compare_panels.py`; a
measurement of the comparator, not a test of any signal)

| | Old panel | New panel |
|---|---|---|
| Rows / symbols | 6,935,355 / 5,719 | 6,528,871 / 4,990 |
| Labels: normal / delisted / gap / unknown | 6,856,032 / 3,238 / 0 / 76,085 | 6,521,082 / 4,011 / 3,569 / 209 |
| Share of labels beating SPY | 44.96% | 45.81% |
| Median 20-day excess vs SPY | −73.3 bps | −56.6 bps |
| Equal-weight universe excess, non-overlapping 20-day periods | −60.5 bps (SE 20.9, n=130) | −30.0 bps (SE 18.4, n=132) |

523,462 rows exist only in the old panel (split-biased universe members, placeholder rows,
post-reuse rows) and 116,978 only in the new one (names the old 320-bar minimum excluded).
The equal-weight universe's shortfall against SPY halves. Any earlier result reported as
"beats the average liquid stock" was measured against a comparator that was too easy to beat.

**Audit of the new panel** (`audit_bar_integrity.py --panel ...swing_panel_10y_v2.parquet`):
placeholder rows in the panel 1,997 → 3; jumps on panel rows 2,866 → 1,077; suspected identity
changes 96 → 59 symbols (the audit reads raw files, so BNKU still appears; the panel's BNKU
rows end 2024-07-24 and its worst 20-day label is −0.74%, against −59% before).
NWLI, DCPH, EVBG and IBTX now stop on their real last trade instead of running flat to the data end.

**Trend signal on the new panel** (`above_ma_300_frac`, top 10%, h=20, 10.87 bps per side,
max_stale 3; FF5+Mom matched 2016-04-01..2026-06-30, n=2,576, NW lag 8; exploratory, the
feature was selected after other families were seen)

| Terminal recovery | Net mean (matched) | Alpha/yr | 95% CI per period | HAC t | Zero-cost alpha (t) |
|---|---|---|---|---|---|
| 1.0 (last price) | +11.10% | −3.67% | [−0.0275%, −0.0017%] | −2.22 | −0.95% (−0.57) |
| 0.3 | +10.09% | −4.67% | [−0.0316%, −0.0055%] | −2.78 | −1.95% (−1.16) |

Loadings: Mkt 0.86, SMB 0.37, HML 0.09, RMW −0.16, CMA 0.12, Mom 0.29; R² 0.92. Data holes:
106 skipped entries, 497 stale marks, 24 delayed exits, 1,046 terminal closes (1,026
unregistered; 20 registered issuer calls). Ten years confirm the 2.4-year reading: the return
is market, size and momentum exposure; net of those and of costs, the alpha is negative, and even
at zero cost it is indistinguishable from zero.

**Still open on this panel**: 1,026 unregistered terminal closes (takeover terms unverified;
bounded by the 1.0 and 0.3 runs), 1,077 unexplained jumps on panel rows, 59 identity suspects,
and the vendor-missing days, which now appear as `gap` labels instead of fake returns.

Reproduce:

```powershell
.\.venv\Scripts\python.exe scripts\compare_panels.py swing_panel_10y.parquet swing_panel_10y_v2.parquet --horizon 20 --common-end
.\.venv\Scripts\python.exe scripts\audit_bar_integrity.py --panel data\panels\swing_panel_10y_v2.parquet
.\.venv\Scripts\python.exe scripts\attribute_swing_trend.py --panel data\panels\swing_panel_10y_v2.parquet --feature above_ma_300_frac --horizon 20 --decile 0.10 --max-stale 3 --terminal-recovery 1.0
```

---

## 11. Ledger 40 and 43 re-measured on the rebuilt panel (2026-12-15)

Measurements, not trials: no signal is selected and nothing is tuned. The ledger is unchanged
(this review does not write it); a draft entry for the operator is at
`data/research/bar_integrity/ledger_draft_remeasure_40_43.json`.

### A second panel defect found on the way: `dollar_volume`

Re-running ledger 40's own script returned a dollar-volume-weighted universe losing **14% per
20-day hold**, which cannot be a return. Cause: the panel builder multiplied the back-adjusted price
by stored volume, and stored volume is raw shares traded, so every later reverse split inflated
earlier turnover by the cumulative factor. BINI's 2016 adjusted price is 7.7×10¹⁷ and it took
100% of the dollar-volume weight for 251 days; SOXS, UVXY and other serial reverse-splitters
dominated the rest. `volume_ratio` is distorted around each split. Fixed in `f045e8d`
(`volume_in_adjusted_shares`, with a reverse-split test) and rebuilt as
`swing_panel_10y_v3.parquet` (6,769,896 rows, to 2026-12-15). **v2 is superseded**: its labels
and price features are correct, its `dollar_volume` and `volume_ratio` are not. The universe
screen and the APEX snapshot compute dollar volume from raw prices and were never affected.

### Ledger 40: the structural handicap

`scripts/study_size_handicap.py`, unchanged apart from `--panel` and `--until`. The old panel
reproduces the ledger (45.8%, −0.50%/hold, t −3.44 vs the ledger's −3.43). 20-session holds;
annualised as the ledger did, (1+x)^12.6−1.

| To 2026-08-25 (ledger's dates) | Ledger 40 / old panel | Rebuilt panel (v3) |
|---|---|---|
| Share of operating companies beating SPY | 45.8% | **46.6%** |
| Equal-weight universe excess per hold | −0.50% (t −3.44), ≈ −6.1%/yr | **−0.27% (t −2.13), ≈ −3.4%/yr** |
| of which weighting (RSP − SPY, index ETFs, not the panel) | −2.4%/yr in the ledger; −2.0%/yr (t −1.78) on today's bar files | same |
| of which breadth (remainder) | ≈ −3.7%/yr | **≈ −1.4%/yr** |
| Top 50 by dollar volume, equal weight | −3.95%/hold (t −7.83) | **−0.08% (t −0.63)** |
| Dollar-volume-weighted universe | −14.0%/hold (artefact) | **+0.02% (t 0.17)**, i.e. SPY |
| √dollar-volume-weighted universe | −11.4%/hold (artefact) | −0.23% (t −2.34) |

The full sample to 2026-12-15 gives the same numbers to within 0.07 points.

What changes in ledger 40's reading:

1. **The handicap is about half as large.** A selection strategy needs about 3.4%/yr of selection
   alpha to draw level with SPY, not 6%. Most of the difference was the 0.30 delisting convention
   and placeholder rows.
2. **Its size caveat was an artefact.** The ledger said the highest-turnover companies underperform
   because they are high-beta. With correct dollar volume, the size gradient is flat (top 50
   −0.08%, bottom half −0.26% per hold) and a dollar-volume-weighted book matches SPY, as it should.
   The handicap is the equal weighting, at every size, not a small-cap effect.
3. **Unchanged:** fewer than half of names beat SPY over 20 days, equal weighting loses to cap
   weighting, and holding the index is the bar.

### Ledger 43: the detection floor

`scripts/measure_detection_floor.py`. The normal-approximation floor reproduces ledger 43's
simulated 4%/yr at its own inputs (3.97%). What a panel study actually runs at, measured on the
trend book (`above_ma_300_frac`, top 10%, h=20, net, 2016-04-01 to 2026-06-30):

- Tracking error vs SPY: **8.9%/yr** (ledger 43 assumed 6%).
- Residual volatility after FF5+Mom: **5.1%/yr**.

Minimum detectable edge at 80% power:

| Bar | Benchmark | 10.2 years | 2.4 years | 33.6 years |
|---|---|---|---|---|
| p<0.05 | excess vs SPY | 7.8% | 16.1% | 4.3% |
| p<0.05 | FF5+Mom alpha | 4.5% | 9.2% | 2.5% |
| registry now, p<0.00185 (27 trials) | excess vs SPY | 11.0% | 22.8% | 6.1% |
| registry now, p<0.00185 (27 trials) | FF5+Mom alpha | **6.3%** | **13.0%** | 3.5% |

Ledger 43's 4%/yr is right for what it measured (33-year SPY-based timing). It is not the floor for
the stock-panel families, which could only have found alpha above roughly 6%/yr (10 years) or
13%/yr (2.4 years). Those rejections say less than "no edge above 4%". Like ledger 43, this assumes
a constant edge and independent noise, so the real floors are higher still.

Reproduce:

```powershell
.\.venv\Scripts\python.exe scripts\study_size_handicap.py --panel swing_panel_10y.parquet --until 2026-08-25
.\.venv\Scripts\python.exe scripts\study_size_handicap.py --panel swing_panel_10y_v3.parquet --until 2026-08-25
.\.venv\Scripts\python.exe scripts\measure_detection_floor.py --panel swing_panel_10y_v3.parquet
```
