# Signal-lab hypotheses

Every `*.yaml` file here is a pre-registered hypothesis spec. The signal lab
(`jarvis/research/signal_lab/`, CLI `scripts/run_signal_lab.py`) tests them on
its own every night and reports. **It never trades.** It imports nothing from
the execution, broker or APEX layers, never writes `strategy_registry.yaml`,
and never touches `AUTONOMOUS_TRADING_ENABLED`.
`tests/safety/test_signal_lab_cannot_trade.py` checks all three; the import
check covers the full import closure, run in a fresh interpreter.

## Lifecycle

```
write spec  ->  register  ->  run once  ->  ledger + registry + report
(this dir)      (hash locked,   (refused if the    (research_ledger.jsonl,
                 weekly cap)     file changed)      hypothesis_registry.jsonl,
                                                    <data>/research/signal_lab/)
```

1. **Write the spec before reading any data.** It fixes the signal, universe,
   entry and exit, horizon, costs, tests and pass thresholds. The schema is
   closed: an unknown key is an error, so a drafted spec cannot carry `adopt`,
   `capital` or a threshold that nothing enforces. `check` validates a spec and
   prints its hashes without reading any data.
2. **Register.** The spec's `spec_hash` (the whole parsed document) goes into
   `hypothesis_registry.jsonl`. From then on, any change to a value makes the
   runner refuse the file; comments may change. A renamed copy has the same
   `behaviour_hash` and is refused as a re-run.
3. **Weekly cap.** At most `MAX_NEW_HYPOTHESES_PER_WEEK` (2) registrations in
   any rolling seven days. `--max-new` can lower that for one pass but cannot
   raise it. Each registration is a trial, and each trial raises the Holm bar
   for every result after it.
4. **Run once.** A recorded run appends exactly one `research_ledger.jsonl`
   line (`entry_type: signal_lab`, `adopt: false`) and closes the registry
   entry. A second recorded run is refused, because it would be a re-roll.
   `run --no-record` reproduces a run without writing anything.
5. **Missing data records nothing.** With no event file or no benchmark bars,
   nothing was learned, so the spec stays pending and the nightly report says
   `BLOCKED`.

## What a run measures

Entry is the first session strictly after the signal is known, at the open.
Exit is the close `horizon_sessions` later. A name that stops printing first is
closed at its last print and kept, not dropped. Returns come from total-return
adjusted open and close, both moved by one factor (`apply_close_factor`, which
is exactly `read(adjust_ohlc=True)`; a unit test pins the two together). Price
and dollar-volume floors read **raw** close and volume as of the signal date.

The unit of observation is the **signal date**: one number per entry date, the
mean net excess return over the benchmark of that date's trades. The per-trade
mean is reported beside it, because month-averaged and per-event results
disagreed in the 2026-09-24 session.

| Test | How |
|---|---|
| Net-of-cost excess | vs the spec's benchmark, minus `round_trip_bps` (floor 21.6), and again at `stress_round_trip_bps` |
| Cluster bootstrap by date | stationary block bootstrap over signal dates, block >= horizon |
| Newey-West / HAC | `newey_west_variance` with lags >= horizon. It already returns the variance of the mean and is not divided again |
| Permutation placebo | each trade's symbol is replaced by a random name that passed the same raw floors on the same signal date; same sessions, same costs |
| Multiple testing | Holm over every trial in the registry. Trials with no machine-readable p-value count as p = 1, which is conservative: the result becomes `m * p` when it is the smallest. Deflated Sharpe is reported alongside |
| Walk-forward | `walk_forward_splits(..., times=entry_dates)`, purged by horizon plus embargo **in sessions** |
| Halves | the sign must hold in both halves of the period |
| Canary | any gross hold above +500% marks the run `untrustworthy` (the split-bug tripwire) |

The five-test gate from `docs/WHAT_WE_FOUND.md`:

1. **Better than the alternative.** The bootstrap 95% CI on net excess vs the
   benchmark excludes zero.
2. **Capturable.** Long-only, next-open entry, behind raw floors. The schema
   refuses `side: short`.
3. **Skill, not mechanics.** Beats at least `placebo_percentile` of the
   random-name placebos.
4. **Survives being paid for.** Mean net is at least `min_net_edge_bps` at
   base cost, and above zero at stress cost.
5. **Predicted in advance.** The spec is hash-locked, the Holm-adjusted p is
   at most `alpha`, the result is positive in both halves, and at least
   `min_positive_fold_share` of folds are positive.

With too few trades or dates, every test is **not assessed**, and that counts
as a failure (verdict `inconclusive`). If all five pass, the verdict is
`inconclusive` with `gate: PASS`, never `adopt`. **Adoption is a human edit to
`strategy_registry.yaml`.** A language model may draft a spec
(`drafted_by: llm`); it can never adopt one.

## Running it

Nightly, inside the existing "JARVIS monitor" task: `scripts/run_scheduler.py`
has a `signal_lab` job at `AfterClose(150m)`, after `overnight_bars` (+30m) and
`apex_snapshot` (+75m). It launches `run_signal_lab.py nightly` as a
subprocess. **Do not create a second scheduled task or re-run
`install_scheduled_task.ps1`.** The job joins the next `--once` pass by itself
(RUNBOOK.md).

By hand, on the desktop:

```powershell
.\.venv\Scripts\python.exe scripts\run_signal_lab.py check hypotheses\SL-insider-large-buy-10d.yaml
.\.venv\Scripts\python.exe scripts\run_signal_lab.py status
.\.venv\Scripts\python.exe scripts\run_signal_lab.py nightly --max-new 1
.\.venv\Scripts\python.exe scripts\run_signal_lab.py run hypotheses\SL-....yaml --no-record
```

Reports are plain text: `<data root>\research\signal_lab\<spec id>_<date>.txt`
and `nightly_<date>.txt`.

## The worked example

`SL-insider-large-buy-10d.yaml`: filing-day open-market insider purchases
summing to $100k or more, excluding 10b5-1 plans, with a $5 raw price floor and
a $10m median raw dollar volume floor. It holds for 10 sessions against SPY,
with entries in 2023-2025. Its inputs on the desktop:

- `data/research/form345/open_market.parquet`, from `scripts/pull_form345.py`
- survivorship-complete daily bars, including SPY, from
  `scripts/backfill_bars.py --source eodhd`

The rationale records what is not clean about the period: trial #23 read
2021-2026 insider data, for clusters at 20 sessions. It also quotes the Mac
EODHD rerun's lead (+1.22% net, p = 0.02) as reported; the lab does not
re-derive that number.

## Comparison specs

A spec with a top-level `design:` key is a two-group test
(`jarvis/research/signal_lab/compare.py`). Use one when the claim is about a
difference, because testing each group alone answers a different question.

- `market_timing`: an index's forward return on days when the conditions hold
  (each names its own `symbol`), against all other days. `direction` is
  `lower` or `higher`. The first of `horizons` decides the gate. The others are
  reported and are added to the Holm family.
- `arm_difference`: one stock entry rule, split into `arm_a` and `arm_b` by
  extra conditions. arm_a is the arm predicted to do better. Entries that fall
  in neither arm still use up the symbol's slot.

Features: `return`, `closing_high`, `distance_from_sma`, `adx` (Wilder) and
`adx_change` (`over` N sessions). Each is read at the signal close.

**Discovery decides, out of sample is reported.** `periods.discovery` feeds the
five-test gate. `periods.out_of_sample` gets the same statistics, which are
printed and never fed back. A result counts as "confirmed" out of sample only
when it has the predicted sign and its month-bootstrap one-sided p is at or
below `tests.oos_alpha`.

The five tests are run on the difference:

1. **Bootstrap.** The month-cluster bootstrap's 95% CI excludes zero in the
   predicted direction, and the sample minimums are met. For timing specs
   those are signal days and episodes (runs more than one horizon apart). For
   arm specs they are entry dates per arm.
2. **Capturable.** Long-only, with floors on raw prices.
3. **Placebo.** For timing specs, the indicator is shifted circularly through
   the period. For arm specs, the labels are shuffled within each month.
4. **Economic.** For timing specs, the effect minus the switching cost must be
   at least `min_net_edge_bps`. For arm specs, the net difference must be at
   least `min_net_edge_bps`, and positive at stress costs.
5. **Pre-registration.** The Holm-adjusted Newey-West p is at or below
   `alpha`, both discovery halves have the predicted sign, and (for arm specs)
   every benchmark agrees.

`costs.model: adv_ladder` charges each trade by its trailing median raw dollar
volume, using the rungs `mac/cost_model.py` declared. `flat` is for an index
switch.

`wisdom_mark` maps a result onto the trading-wisdom bank by a fixed rule:

- gate FAIL and out of sample not confirmed: `tested_failed`
- anything else: `tested_mixed`

The bank never says more than mixed, because passing is not adoption.

`hypotheses/drafts/` holds specs that cannot run yet. Each one says why, and
the nightly pass never reads that folder.

### Running on the Mac's EODHD cache

The Mac has no bar store. It does have the raw EODHD JSON from the insider
studies. Load it into a store, then point the lab at that store:

```bash
python scripts/import_eodhd_cache.py --out /path/to/labdata
JARVIS_DATA_ROOT=/path/to/labdata python scripts/run_signal_lab.py run hypotheses/SL-....yaml
```

The cache only covers names that had an insider buy at some point (delisted
ones included). Treat it as a convenience sample, not the market.

## Known limits

- **One run per spec.** No prospective mode re-evaluates a spec as new
  sessions arrive; `H-b0017b2582` is the hand-run example of that shape.
- **Event dates are trusted to be public dates.** The field is named
  `known_date_column` to make that choice explicit; the lab cannot verify it.
- **Delisting returns are the last print**, not a CRSP-style delisting return.
- **Event and price-rule specs have no out-of-sample split**; comparison specs
  do. An event spec's `period` is its whole test.
- **Price-rule features** are `return`, `distance_from_sma` and
  `relative_dollar_volume`. The last uses dollar volume rather than share
  volume, because share counts jump at every split.
