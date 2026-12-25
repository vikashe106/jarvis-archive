# What the paper books can and cannot decide (plan P2 #9, 2026-09-25)

## The power calculation

A 7-10 name book moves around SPY with a daily tracking error of about
**1.13% (18%/yr)**: the median over 200 random 8-name books drawn from the
current liquid universe, 2021-2026, fully invested, total return. With paired
daily returns, 80% power and 5% two-sided significance, the trading days
needed to detect a true average outperformance of

| true edge vs SPY | trading days | years |
|---|---|---|
| 10%/yr | ~6,400 | ~25 |
| 4%/yr (the project's detection floor) | ~40,000 | ~158 |
| 2%/yr | ~160,000 | ~633 |

(n = ((1.96 + 0.84) x sigma_daily / edge_daily)^2; dependence and partial
investment make it worse, not better.) "30 closed trades" was a reporting
threshold, not a design; overlapping, correlated positions carry far less
information than 30 independent observations.

## So

- **No paper result will confirm or reject a stock-selection edge of
  plausible size in any practical horizon.** The books will not be the basis
  for promoting a strategy, and no confirmatory paper hypothesis is
  registered: its evaluation interval would be decades.
- The paper books are for **operational validation**: fills, stops, order
  lifecycle, costs and turnover, feasibility at the real account size,
  recovery after downtime, data freshness -- and for catching **gross failure**
  (the weekly review's drawdown pause, which needs no statistics).
- APEX vs AI basket vs SPY is reported as a **paired daily description** (same
  dates, same mechanics), with its confidence interval, never as a verdict. A
  large gap over a few months is exactly what noise produces at 18%/yr
  tracking error.
- Evidence about an edge has to come from **history** (pre-registered,
  held-out, placebo-controlled -- the research programme), where decades are
  available, not from forward paper trading.

The weekly review prints the live version of this: observed tracking error
once 20 daily observations exist, the days needed at that error, and the
paired APEX-minus-AI difference with its interval.
