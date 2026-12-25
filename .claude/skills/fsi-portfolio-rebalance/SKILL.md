---
name: fsi-portfolio-rebalance
description: 'Rebalancing mechanics for the operator''s real accounts: drift against target weights, trades needed, tax and cost impact. Use AFTER jarvis-screen has produced target weights, or when the operator gives their own targets ("how far am I from my targets"). Adapted for JARVIS from Anthropic''s financial-services-plugins (MIT).'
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

**For this skill:** Targets come from jarvis-screen (`jarvis optimize` / `jarvis pipeline`) or from the operator, never invented here. Current book from `jarvis xray --account 0001`. The output is a list for the operator to review and place by hand: JARVIS places no orders and this skill never calls a broker write tool.

---

# Portfolio Rebalance

description: Analyze portfolio allocation drift and generate rebalancing trade recommendations across accounts. Considers tax implications, transaction costs, and wash sale rules. Triggers on "rebalance", "portfolio drift", "allocation check", "rebalancing trades", or "my portfolio is out of balance".

## Workflow

### Step 1: Current State

For each account, capture:
- Account type (taxable, IRA, Roth, 401k)
- Holdings with current market value
- Cost basis (for taxable accounts)
- Unrealized gains/losses per position

### Step 2: Drift Analysis

Compare current allocation to IPS targets:

| Asset Class | Target % | Current % | Drift | $ Over/Under |
|------------|----------|-----------|-------|-------------|
| US Large Cap Equity | | | | |
| US Small/Mid Cap | | | | |
| International Developed | | | | |
| Emerging Markets | | | | |
| Investment Grade Bonds | | | | |
| High Yield / Credit | | | | |
| TIPS / Inflation Protected | | | | |
| Alternatives | | | | |
| Cash | | | | |

Flag positions exceeding the rebalancing band (typically ±3-5%).

### Step 3: Trade Recommendations

Generate trades to bring allocation back to target:

**Tax-Aware Rebalancing Rules:**
- Prefer rebalancing in tax-advantaged accounts (IRA, Roth) first — no tax consequences
- In taxable accounts, avoid selling positions with large short-term gains
- Harvest losses where possible while rebalancing
- Watch for wash sale rules (30-day window) across all accounts
- Consider directing new contributions to underweight asset classes instead of trading

**Trade List:**

| Account | Action | Security | Shares/$ | Reason | Tax Impact |
|---------|--------|----------|----------|--------|-----------|
| | Buy/Sell | | | Rebalance / TLH | ST gain / LT gain / Loss |

### Step 4: Asset Location Review

Optimize which assets are held in which account types:
- **Tax-deferred (IRA/401k)**: Bonds, REITs, high-turnover funds (highest tax drag)
- **Roth**: Highest expected growth assets (tax-free growth)
- **Taxable**: Tax-efficient equity (index funds, ETFs, munis), tax-loss harvesting candidates

### Step 5: Implementation

- Total trades by account
- Estimated transaction costs
- Estimated tax impact (realized gains/losses)
- Net effect on allocation drift

### Step 6: Output

- Drift analysis table
- Recommended trade list (Excel)
- Tax impact summary
- Before/after allocation comparison

## Important Notes

- Don't rebalance for rebalancing's sake — small drift within bands is fine
- Tax costs can outweigh rebalancing benefits in taxable accounts — calculate the breakeven
- Consider pending cash flows (contributions, withdrawals, RMDs) before trading
- Check for any client-specific restrictions (ESG, concentrated stock, lockups)
- Document rationale for every trade for compliance records
- Wash sale rules apply across accounts — coordinate trades across the household
