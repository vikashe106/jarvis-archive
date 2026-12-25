---
name: jarvis-screen
description: "The full JARVIS equity process: screen, verify, value, diversify and report. MANDATORY whenever the operator asks for the best stocks or names from the screen, stock ideas or picks, what to buy, a model or optimal portfolio, how to rebalance or diversify, which sectors or tech names look best, or to evaluate, value or compare a specific stock or their holdings. Do not answer such a question from memory or from an earlier session's tables: run the tools."
---

# JARVIS screen and evaluation

Every request of the kinds in the description runs the whole process below,
every time, with today's data. Earlier results in the conversation are context,
never a substitute for a fresh run. The rules in `CLAUDE.md` (zero fabrication,
no orders, the operator decides) apply throughout.

Run commands from `C:\Users\you\jarvis` with `.\jarvis.cmd`. Long commands
(`pipeline` takes about two minutes) run in the background; do not poll.

## 1. Current state (always)

1. `jarvis xray --account 0001` -- the real book, its risk and the book file
   the optimizer and the Mac evaluator size against.
2. `jarvis refdata status` -- if Damodaran or JKP data is missing or older than
   35 days, `jarvis refdata refresh`.
3. Prices: the X-ray and pipeline refuse stale data on their own; if they do,
   say so and stop rather than work around it.

## 2. The ranked list (any "best stocks" or portfolio question)

`jarvis pipeline` with the operator's constraints mapped to flags:

| Operator says | Flag |
|---|---|
| more or less tech | `--tech-min` / `--tech-max` (default 0.50 to 0.60) |
| names to consider ("look at MU, AMD") | `--include MU,AMD` |
| names to avoid | `--exclude ...` |
| a correlation limit | `--max-corr` (default 0.70) |
| how many names | `--n-tech`, `--n-nontech` |

It runs the factor screen (about 1,400 names), the six-part deep score with
the reverse DCF, the SEC cross-check, the Benford screen, correlation-capped
selection, the maximum-diversification optimizer, the risk report, and finally
the macro regime panel and 14-day catalysts for the chosen names, and writes `data/research/notes/pipeline_<date>.md`, which must pass its own
fabrication check. For a list without a portfolio, `jarvis screen --deep`
(add `--tech` or `--non-tech`).

## 3. Depth on the names that matter

For each finalist the operator will act on, and any name they asked about:

- `jarvis value SYM` -- reverse DCF, sensitivity grid, comps. Report the growth
  the price implies against the reported record; never a fair value.
- `jarvis fundamentals SYM` -- every disagreement is reported, not resolved.
- `jarvis benford SYM` -- a prompt to read the filing, never a finding.
- `jarvis context SYM ...` -- 8-K item codes (FILED), tagged headlines
  (CONFIRMED by an 8-K within a day, or UNVERIFIED), and the macro regime panel
  (growth, inflation, rates, credit, financial conditions, sentiment from FRED,
  with percentiles and the stated flag rules). The pipeline report already
  carries both; quote it, and summarize headlines in your own words.
- `jarvis context --learn` -- what each logged event type was followed by.
  Quote it only with its n and interval; under 30 events it has no statistics.
- Web search for what the tools cannot see (the Fed's latest guidance, sector
  narratives, the AI-capex cycle), every claim cited. News and macro inform the
  write-up; they do not change the ranking unless `--learn` has shown an effect.

## 4. Holdings questions

`jarvis holdings --account 0001` for the review prompts on what is held.

## 5. Written research

A note on one company: `jarvis note new SYM`, write Thesis and Risks from its
tables, then `jarvis note check FILE` must PASS before the note is presented.
Optional pressure test: the `llm-council` skill, fed the evidence, under the
council rules in `CLAUDE.md`.

## 6. The answer

- Rank by the pipeline's output. Every number comes from this session's tool
  output, with its source; anything else is UNKNOWN or marked UNVERIFIED.
- Give each name's case for, case against and what was not checked.
- Show the portfolio math: weights, risk shares, volatility, diversification
  ratio, effective bets, the largest pair correlation.
- Say plainly: not a licensed advisor; a rules-based model, not a trade list;
  JARVIS places no orders.
- Usage: run each command once per request and reuse its output; do not repeat
  a step that already produced the number.
