---
name: fsi-morning-note
description: 'Morning note for the operator: overnight and pre-market moves, macro regime, news and catalysts for the holdings and watchlist, in one short read. Use for "morning note", "what do I need to know today", "brief me before the open". Adapted for JARVIS from Anthropic''s financial-services-plugins (MIT).'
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

**For this skill:** Sources: `jarvis xray --account 0001` (holdings), `jarvis context SYMS` (8-Ks, tagged news, macro regime panel), `recent_catalysts`, and live quotes from the read-only Robinhood quote tool. Headlines are summarised in your own words, each tagged CONFIRMED or UNVERIFIED as `jarvis context` reports it.

---

# Morning Note

description: Draft concise morning meeting notes summarizing overnight developments, trade ideas, and key events for coverage stocks. Designed for the 7am morning meeting format — tight, opinionated, actionable. Triggers on "morning note", "morning meeting", "what happened overnight", "trade idea", "morning call prep", or "daily note".

## Workflow

### Step 1: Overnight Developments

Scan for relevant events across coverage universe:

**Earnings & Guidance**
- Any coverage companies reporting overnight or pre-market?
- Earnings surprises (beat/miss on revenue, EPS, key metrics)
- Guidance changes (raised, lowered, maintained)

**News & Events**
- M&A announcements or rumors
- Management changes
- Product launches or regulatory decisions
- Analyst upgrades/downgrades from competitors
- Macro data or policy changes affecting the sector

**Market Context**
- Overnight futures / pre-market moves
- Sector ETF performance
- Relevant commodity or currency moves
- Key economic data releases today

### Step 2: Morning Note Format

Keep it tight — a morning note should be readable in 2 minutes:

---

**[Date] Morning Note — [Analyst Name]**
**[Sector Coverage]**

**Top Call: [Headline — the one thing PMs need to hear]**
- 2-3 sentences on the key development and why it matters
- Stock impact: price target, rating reiteration/change

**Overnight/Pre-Market Developments**
- [Company A]: One-line summary of earnings/news + our take
- [Company B]: One-line summary + our take
- [Sector/Macro]: Relevant sector-wide development

**Key Events Today**
- [Time]: [Company] earnings call
- [Time]: Economic data release (expectations vs. our view)
- [Time]: Conference or investor day

**Trade Ideas** (if any)
- [Long/Short] [Company]: 1-2 sentence thesis + catalyst
- Risk: What would make this wrong

---

### Step 3: Quick Takes on Earnings

If a coverage company reported, provide a quick reaction:

| Metric | Consensus | Actual | Beat/Miss |
|--------|-----------|--------|-----------|
| Revenue | | | |
| EPS | | | |
| [Key metric] | | | |
| Guidance | | | |

**Our Take**: 2-3 sentences — is this good or bad for the stock? Does it change our thesis?

**Action**: Maintain / Upgrade / Downgrade rating? Adjust price target?

### Step 4: Output

- Markdown text for email/Slack distribution
- Word document if formal distribution is needed
- Keep to 1 page max — PMs and traders won't read more

## Important Notes

- Be opinionated — morning notes that just summarize news without a view are useless
- Lead with the most important thing — don't bury the headline
- "No news" is a valid morning note — say "nothing material overnight, maintaining positioning"
- Distinguish between actionable events (earnings, M&A) and noise (minor analyst notes, non-events)
- Time-stamp your takes — if you're writing at 6am, note that pre-market may change by open
- If you're wrong, own it in the next morning note — credibility matters more than being right every time
