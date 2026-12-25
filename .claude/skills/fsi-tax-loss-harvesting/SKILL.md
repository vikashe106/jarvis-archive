---
name: fsi-tax-loss-harvesting
description: 'Tax-loss harvesting review of the operator''s taxable holdings: positions at a loss, wash-sale windows, and replacement candidates that are not substantially identical. Use for "any tax losses to harvest", "can I sell X at a loss". Adapted for JARVIS from Anthropic''s financial-services-plugins (MIT).'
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

**For this skill:** Positions and lots from `jarvis xray --account 0001` and the web app's wash-sale check (/api/tax, Real money page); recent buys from Robinhood order history (read-only). Not tax advice: name what was not checked (other accounts, a spouse's accounts, IRAs) since they can trigger a wash sale too.

---

# Tax-Loss Harvesting

description: Identify tax-loss harvesting opportunities across taxable accounts. Finds positions with unrealized losses, suggests replacement securities, and tracks wash sale windows. Triggers on "tax-loss harvesting", "TLH", "harvest losses", "tax losses", "unrealized losses", or "year-end tax planning".

## Workflow

### Step 1: Identify Candidates

Scan taxable accounts for positions with unrealized losses:

| Security | Asset Class | Cost Basis | Current Value | Unrealized Loss | Holding Period | % Loss |
|----------|-----------|-----------|---------------|-----------------|---------------|--------|
| | | | | | ST / LT | |

**Prioritize by:**
1. Largest absolute loss (biggest tax benefit)
2. Short-term losses first (offset short-term gains taxed at ordinary income rates)
3. Positions with the largest % loss (less likely to recover quickly)

### Step 2: Gain/Loss Budget

Calculate the client's tax situation:

| Category | Amount |
|----------|--------|
| Realized short-term gains YTD | |
| Realized long-term gains YTD | |
| Realized losses YTD | |
| Net gain/(loss) position | |
| Carryforward losses from prior years | |
| **Target harvesting amount** | |

**Tax savings estimate:**
- Short-term losses × marginal ordinary income rate
- Long-term losses × capital gains rate
- Up to $3,000 net loss deduction against ordinary income
- Excess carries forward

### Step 3: Replacement Securities

For each harvest candidate, suggest a replacement that:
- Maintains similar market exposure (same asset class, sector, geography)
- Is NOT "substantially identical" (wash sale rule)
- Has similar risk/return characteristics

| Sell | Replace With | Reason | Tracking Error Risk |
|------|-------------|--------|-------------------|
| SPDR S&P 500 (SPY) | iShares Core S&P 500 (IVV) | Same index, different fund family | Minimal |
| Vanguard Total Intl (VXUS) | iShares MSCI ACWI ex-US (ACWX) | Similar exposure, different index | Low |
| Individual stock ABC | Sector ETF (XLK) | Broader exposure, no wash sale risk | Moderate |

### Step 4: Wash Sale Check

Before executing, verify no wash sales:

- Check ALL accounts in the household (taxable, IRA, Roth, spouse accounts)
- 30-day lookback: Did we buy substantially identical securities in the last 30 days?
- 30-day forward: Block repurchase of the same security for 30 days
- Check for dividend reinvestment plans (DRIPs) that could trigger wash sales
- Document the wash sale window for each trade

| Security Sold | Wash Sale Window Start | Window End | DRIP Active? | Risk |
|--------------|----------------------|-----------|-------------|------|
| | | | | |

### Step 5: Execution Plan

| Trade # | Account | Action | Security | Shares | Est. Proceeds | Est. Loss | Replacement | Notes |
|---------|---------|--------|----------|--------|--------------|-----------|-------------|-------|
| | | Sell | | | | | | |
| | | Buy | | | | | | |

**Summary:**
- Total estimated losses harvested: $
- Estimated tax savings: $ (at marginal rate of %)
- Net portfolio impact: minimal (replacement securities maintain exposure)
- Wash sale window management: [dates]

### Step 6: Post-Harvest Tracking

After 30+ days, optionally:
- Swap back to original securities (if preferred)
- Maintain replacement securities (if no reason to switch back)
- Update cost basis records
- Document for tax reporting

### Step 7: Output

- Harvest opportunity list (Excel)
- Trade execution sheet
- Wash sale tracking calendar
- Tax savings estimate summary
- Replacement security rationale

## Important Notes

- Wash sale rules are strict — violations disallow the loss AND adjust cost basis
- Substantially identical means same security, not same asset class — ETFs tracking different indexes are generally fine
- Always coordinate across all household accounts including retirement accounts
- Consider the long-term cost basis step-down — harvesting resets cost basis, which means more gains later
- Year-end is prime harvesting season but opportunities exist throughout the year
- Mutual fund capital gains distributions in December can create additional harvesting urgency
- Document everything for tax reporting and compliance
- Not all losses are worth harvesting — transaction costs and tracking error have real costs
