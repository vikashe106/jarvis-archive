# What JARVIS took from Tsay, *Analysis of Financial Time Series* (2nd ed.)

Operator supplied the book on 2026-12-13 and asked for its valuable ideas to be
adopted into JARVIS. This note records what was adopted, what was not, and
why. Section numbers are the book's.

## Adopted (code: `jarvis/statistics/volatility.py`, `jarvis/research/vol_snapshot.py`)

| Idea | Section | Where | Why it matters here |
|---|---|---|---|
| Returns are uncorrelated but not independent; volatility clusters | 1.2, 3.1 | module docstring; ARCH-LM test | A 252-day equal-weight vol reacts months late to a regime change, so stops set from it are too tight exactly when a stock has just become volatile. |
| Ljung-Box Q(m) and Engle's ARCH-LM test | 2.2, 3.3.1 | `ljung_box`, `arch_lm` | Tests, per name, whether constant-variance sizing is misspecified. |
| RiskMetrics EWMA, lambda 0.94 | 7.2 | `ewma_variance` | Fast, parameter-light conditional volatility. |
| GARCH(1,1) by Gaussian QMLE; l-step forecasts mean-revert | 3.5 | `fit_garch11`, `garch_path` | A shock decays at a measured half-life; a fit that is non-stationary returns None rather than a default. |
| k-day variance is the sum of l-step forecasts, not k x today | 7.3.1, eq. 7.10 | `horizon_variance` | The swing horizon is 2-20 days; the square-root rule only holds for a zero-mean IGARCH (7.2.1). |
| Range estimators: Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang | 3.15.2 | four functions | 5-8x the efficiency of close-to-close, so 20 days say what 100+ would. Yang-Zhang alone includes the overnight gap, which a regular-hours stop cannot protect. |
| Roll effective spread from the bid-ask bounce | 5.2 | `roll_spread` | Kept for intraday data. Left out of the daily snapshot: on daily closes it measured SPY at 52 bp, which is noise, not spread. |
| Several VaR methods, reported as a range | 7.6.1 | `var_range` | The book shows the methods disagree substantially and recommends looking at all of them. None is chosen after the fact. |

The nightly `volatility_daily` scheduler job (210 min after the close, top 200
research names, about 5 minutes) writes one row per name to
`data/research/volatility/{date}.parquet`.

## A bug the book's framing caught

The first real-data run showed GARCH long-run vol for NVDA and AVGO at about
2.5x their 252-day figure. The cause was in the new code, not the data: it read
the raw `close`, and both stocks split 10:1 in mid-2024 (NVDA 2024-06-10, AVGO
2024-07-15), each a log return of -2.30 in raw prices. Reading `adj_close` with
`adjust_ohlc=True` fixed it; `tests/unit/test_vol_snapshot.py` guards it.

## Example output (EODHD/Tiingo bars in `data/historical`, last bar 2026-12-10, AVGO 2026-12-11; computed 2026-12-13)

Annualised volatility, and 5-day 1% VaR as a fraction of position value.

| Name | 252-day close | EWMA | Yang-Zhang 20d | GARCH 5-day | GARCH half-life (days) | ARCH-LM p | VaR riskmetrics | VaR GARCH-t5 | VaR empirical |
|---|---|---|---|---|---|---|---|---|---|
| SPY | 0.154 | 0.253 | 0.286 | 0.220 | 10.4 | 0.000 | 0.083 | 0.078 | 0.048 |
| NVDA | 0.515 | 1.025 | 1.413 | 0.715 | 7.2 | 0.000 | 0.336 | 0.252 | 0.163 |
| MU | 0.882 | 1.124 | 1.147 | 1.136 | 173.7 | 0.000 | 0.368 | 0.404 | 0.219 |
| LLY | 0.350 | 0.295 | 0.296 | 0.329 | 5.1 | 0.507 | 0.097 | 0.114 | 0.122 |
| AVGO | 0.513 | 0.727 | 0.713 | 0.691 | 33.7 | 0.254 | 0.238 | 0.244 | 0.155 |

Read: for SPY, NVDA, MU and AVGO, every conditional estimate is above the
252-day figure, so stops set from the 252-day figure are tighter than recent
behaviour justifies. LLY is the opposite case: it shows no ARCH effect, and the
estimators agree.

## Not adopted, deliberately

- **No change to the registered experiment H-e993e7f5df.** Its stops and
  share counts come from the 252-day figure in `apex.datafeed`. Switching to
  GARCH or Yang-Zhang stops is a rule change, so it would be a new,
  pre-registered hypothesis, not an edit.
- **No mean (alpha) models from chapters 2 and 4** (ARMA, threshold,
  Markov-switching forecasts of returns). Twenty pre-registered trials found no
  return edge in this data; fitting richer mean equations to the same data is
  the search the research ledger warns against.
- **Not yet built:** EVT / generalised Pareto tail VaR (ch. 7.5-7.7), PCA
  statistical factors for risk clusters (ch. 9), EWMA correlation (10.1),
  Kalman time-varying beta (11.3.1). Candidates, in that order, if the risk
  side needs them.

## Candidate tests

1. Not run. Does a GARCH 5-day stop distance, versus the 252-day one, change
   the stop-out rate and the net expectancy of the catalyst sleeves? Only after
   H-e993e7f5df has its own sample, and only as a new pre-registered hypothesis.
2. Run 2026-12-13 (forecast quality only, no trading). Do the conditional
   estimators forecast next-5-day realised variance better than the 252-day
   figure? Walk-forward on today's top 50 research names (47 with enough
   history), 24 origins per name every 21 sessions, 1,128 rows; each forecast
   uses only bars up to its origin. Ledger entry: `forecast_evaluation`,
   verdict inconclusive, not adopted.

   | Estimator | Mean QLIKE (lower is better) | QLIKE vs 252-day, 95% block-bootstrap CI | MSE x 1e6 |
   |---|---|---|---|
   | 252-day close | 0.935 | (benchmark) | 362 |
   | EWMA | 0.789 | -0.145 [-0.236, -0.052] | 338 |
   | Yang-Zhang 20-day | 0.816 | -0.119 [-0.217, -0.025] | 374 |
   | GARCH(1,1) | 0.761 | -0.174 [-0.283, -0.063] | 341 |

   Every conditional estimator beats the 252-day figure on QLIKE, and GARCH
   is best. The verdict stays inconclusive because:
   - the bootstrap blocks run over rows ordered name-then-origin, so they miss
     correlation across names on the same date and the intervals are probably
     too narrow;
   - the universe is today's names, so it is survivorship-biased;
   - Yang-Zhang is worse than the 252-day figure on MSE, so the ranking
     depends on the loss.

   This supports writing candidate 1 as a pre-registered test later. It
   changes no live rule.
