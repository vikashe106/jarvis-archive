---
name: fsi-thesis-tracker
description: 'Track the investment thesis of each holding: the pillars, the measurable signals that confirm or break each, and their current state. Use for "is my thesis still intact on X", "review my holdings'' theses", or after news on a held name. Adapted for JARVIS from Anthropic''s financial-services-plugins (MIT).'
---

# JARVIS rules for this skill (read first; they override the text below)

Adapted for JARVIS from Anthropic's financial-services-plugins (MIT). The workflow below is upstream's, unchanged. Where it conflicts with
these rules or with `CLAUDE.md`, these rules win.

1. **Zero fabrication.** Every number comes from a tool call or code run in this
   session, with its source and as-of date; missing data is UNKNOWN, never
   estimated; arithmetic is done in code. (`CLAUDE.md`, `docs/RESEARCH_PLAYBOOK.md` §1.)
2. **Data comes from JARVIS, not from terminals this machine does not have.**

   | The workflow asks for | Use |
   |---|---|
   | Prices, returns, market cap, volatility | `jarvis xray`, `jarvis value SYM`, `jarvis screen --deep` (EODHD / Tiingo, dated) |
   | Reported financials (10-K, 10-Q, 8-K) | `jarvis fundamentals SYM` (SEC EDGAR, cross-checked; gated on `filed`) |
   | Valuation inputs, reverse DCF, comps | `jarvis value SYM`; ERP and industry betas via `jarvis refdata` (Damodaran) |
   | Filings, events, catalysts, news | `jarvis context SYM`, `recent_catalysts`, `data/live/catalysts.jsonl` |
   | Consensus, earnings dates, transcripts | Alpha Vantage / FMP tools, labelled "consensus (source, date)": consensus is never truth |
   | Holdings, cost basis | `jarvis xray --account 0001`, `jarvis holdings --account 0001` (read-only) |
   | CapIQ, FactSet, Bloomberg, Daloopa, PitchBook, LSEG | not available: UNKNOWN. Never fill from memory. |

   The same tools exist over MCP as `mcp__jarvis__*`; prefer them when loaded.
3. **Analysis, never an instruction.** Where the workflow asks for a Buy/Hold/Sell
   rating or a price target, give the evidence verdict instead, the growth the
   price implies (reverse DCF), and any forward valuation as a range labelled
   "value under stated assumptions, not a target". Nothing here becomes an order
   or an input to sizing (safety invariant 4). The operator decides and trades by
   hand. Say once: not a licensed advisor.
4. **Written output** goes through `jarvis note new SYM` (evidence file) and its
   markdown must pass `jarvis note check FILE` before it is shown as finished.
   Excel (openpyxl) and Word (python-docx) files may be built from that same
   checked content, saved in `data/research/notes/`; every number in them must
   also be in the checked markdown. PowerPoint (python-pptx) is not installed:
   use markdown or Word instead.
5. **Scope:** long-only US equities and ETFs, 2 to 20 day swings, and the
   operator's own holdings (real money: Robinhood ••••0001, read-only). Picks,
   portfolios and rebalancing targets always come from the `jarvis-screen` skill;
   run its steps 1 and 3 for the evidence before this workflow.

**For this skill:** Holdings from `jarvis xray --account 0001` and `jarvis holdings --account 0001`; signals from `jarvis fundamentals`, `jarvis context` and `jarvis value`. A broken pillar is reported to the operator as analysis, never as a sell instruction.

---

# Thesis Tracker

description: Maintain and update investment theses for portfolio positions and watchlist names. Track key data points, catalysts, and thesis milestones over time. Use when updating a thesis with new information, reviewing position rationale, or checking if a thesis is still intact. Triggers on "update thesis for [company]", "is my thesis still intact", "thesis check", "add data point to [company]", or "review my positions".

## Workflow

### Step 1: Define or Load Thesis

If creating a new thesis:
- **Company**: Name and ticker
- **Position**: Long or Short
- **Thesis statement**: 1-2 sentence core thesis (e.g., "Long ACME — margin expansion from pricing power + operating leverage as mix shifts to software")
- **Key pillars**: 3-5 supporting arguments
- **Key risks**: 3-5 risks that would invalidate the thesis
- **Catalysts**: Upcoming events that could prove/disprove the thesis (earnings, product launches, regulatory decisions)
- **Target price / valuation**: What's it worth if the thesis plays out
- **Stop-loss trigger**: What would make you exit

If updating an existing thesis, ask the user for the new data point or development.

### Step 2: Update Log

For each new data point or development:

- **Date**: When this happened
- **Data point**: What changed (earnings beat, management departure, competitor move, etc.)
- **Thesis impact**: Does this strengthen, weaken, or neutralize a specific pillar?
- **Action**: No change / Increase position / Trim / Exit
- **Updated conviction**: High / Medium / Low

### Step 3: Thesis Scorecard

Maintain a running scorecard:

| Pillar | Original Expectation | Current Status | Trend |
|--------|---------------------|----------------|-------|
| Revenue growth >20% | On track | Q3 was 22% | Stable |
| Margin expansion | Behind | Margins flat YoY | Concerning |
| New product launch | Pending | Delayed to Q2 | Watch |

### Step 4: Catalyst Calendar

Track upcoming catalysts:

| Date | Event | Expected Impact | Notes |
|------|-------|-----------------|-------|
| | | | |

### Step 5: Output

Thesis summary suitable for:
- Morning meeting discussion
- Portfolio review
- Risk committee presentation

Format: Concise markdown or Word doc with the scorecard, recent updates, and current conviction level.

## Important Notes

- A thesis should be falsifiable — if nothing could disprove it, it's not a thesis
- Track disconfirming evidence as rigorously as confirming evidence
- Review theses at least quarterly, even when nothing dramatic has happened
- If the user manages multiple positions, offer to do a full portfolio thesis review
- Store thesis data in a structured format so it can be referenced across sessions
