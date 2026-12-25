# What we found, and what counts as an edge
> **Qualification added 2026-12-12.** Historical trial counts, account figures and data-cost
> scenarios below are dated. The operator excludes EODHD from the current hurdle. Retain implementation
> costs. See `research_ledger.jsonl` entries 45, 48 and 56. Correcting split look-ahead changed measured
> equal-weight excess versus SPY over 20 sessions from −0.61% to −0.25%. Earlier universe-dependent
> estimates require qualification. No trial was reclassified. See `docs/SYSTEM_MAP.md` for current paths.

A standing reference, because the terminal scrolls and this keeps mattering.
Everything here is measured and every number has a ledger entry behind it.

---

## What counts as an edge — five tests

Something must pass **all five**. Each one killed something different here.

**1. Better than what you'd otherwise hold.**
Not better than zero, not better than cash, not better than the universe
average — better than the thing the account would actually buy instead.
Ranking stocks is easy; three families did it well and still lost to SPY.

**2. Capturable given the constraints.**
A cross-sectional signal pays if you hold the top *and short the bottom*.
Long-only gets half. PEAD was t=2.75 against its cohort and t=1.66 against SPY:
same effect, different question, and only one of them is a portfolio you can
own.

**3. Skill, not mechanics.**
Being out of the market a quarter of the time cuts drawdown automatically.
Holding exposure fixed and shuffling returns separates timing from absence.
Volatility targeting and multi-asset trend both showed ~43% drawdown
improvements; both failed this. SMA200 passed at the 100th percentile.

**4. Survives being paid for.**
21.6bps a round trip, short-term gains taxed as ordinary income, plus spread
and slippage. Turnover is the multiplier: the same signal costs 10.8%/yr at a
five-day hold and 2.7%/yr at twenty days.

**5. Predicted in advance.**
Written down before looking, corrected for every trial already run, sign holding
in both halves. This eliminates the most candidates and is the easiest to skip.

### The underlying idea

    return = risk premium + factor exposure + luck + edge

An edge is **only the last term**. The earnings premium was real — +44bps,
t=3.73 — and it was a *risk premium*, payment for holding a binary event. You
get it by taking risk, which anyone can do.

### Two bars specific to this account

- **Big enough to see.** Detection floor is 4%/yr. Smaller is invisible, not
  absent.
- **Big enough to matter.** Break-even is $22,650 at that edge size.

---

## What twenty trials actually found

**No return edge survived.** Eleven cross-sectional families, then index timing,
overlays, and multi-asset trend. Best excess anywhere: −0.31%/yr.

**One risk claim survived.** Faber's 200-day filter on SPY:

| | SPY | SMA200 rule |
|---|---|---|
| Return | 10.87%/yr | 10.45%/yr |
| Sharpe | 0.59 | **0.83** |
| Max drawdown | −55.2% | **−24.5%** |
| Turnover | 0 | 0.64×/yr |

Drawdown placebo at the 100th percentile — better than all 500 exposure-matched
shuffles. It makes no money. It changes what a crash costs.

**Three structural facts that explain the rejections:**

- Only **45.8%** of stocks beat SPY over 20 sessions. Picking at random loses.
- An equal-weight long-only book gives up **~6%/yr** to a cap-weighted index
  before any signal fires. RSP isolates 2.4pp of that as pure weighting.
- The **detection floor is 4%/yr**. A 1%/yr edge is found 1% of the time.

**What "high upside" actually is.** The top 20 names by trend score, over ten
years: best 1% of outcomes +66.5% against the universe's +35.2%; worst 1%
−46.7% against −29.9%. Wider distribution, unchanged mean. Versus the universe
the top 20 returned **−0.17%** over 20 days, t=−0.42.

---

## The capital arithmetic

Trading costs are proportional and size-neutral. Data cost is fixed. A fixed
cost against a proportional return is a wall only capital clears.

| Capital | Return needed just to cover costs |
|---|---|
| **$1,500** | **57.1%/yr** |
| $10,000 | 8.9% |
| $25,000 | 3.7% |
| $100,000 | 1.2% |

Break-even: a 1%/yr edge needs $109,000; 2%/yr needs $48,000; 4%/yr — the
smallest edge provable here — needs $22,650.

At $1,500, a *perfect* 4%/yr edge still loses **$560/yr** after costs, data and
tax. That is not a research question.

The drawdown claim is the one thing that scales usefully at this size: cutting
the worst case from −55% to −25% is worth **$462** here, $30,650 on $100,000.
Worth nothing in a normal year — which is the honest way to describe insurance.

*(Data cost is a $600/yr placeholder at public list price; the real figure
scales every threshold above linearly.)*

---

## Where trading stands

All three live-trading authorizations are **off** and the strategy registry is
**empty**. Neither is the bottleneck: there is nothing validated to trade.

Enabling them would remove a safety layer and change nothing else.

---

## Re-running any of this

Every study is deterministic and re-runnable. Send output to a file rather than
scrolling:

```powershell
.\.venv\Scripts\python.exe scripts\study_capital_economics.py > out.txt
notepad out.txt
```

| Question | Script |
|---|---|
| What does an edge have to clear? | `scripts\study_detection_power.py` |
| Why do equal-weight books lose? | `scripts\study_size_handicap.py` |
| Does index timing work? | `scripts\study_index_timing.py` |
| What is my account size worth? | `scripts\study_capital_economics.py` |
| Rank the universe today | `scripts\rank_and_backtest_top_names.py` |

Full detail: `docs/RESEARCH_FINDINGS.md`, `research_ledger.jsonl` (45 entries),
`hypothesis_registry.jsonl` (19 trials).
