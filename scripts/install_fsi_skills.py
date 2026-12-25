"""Install Anthropic financial-services skills into JARVIS as Claude Code skills.

Source: external/finrobot/finrobot_desktop/skills (FinRobot's conversion of
anthropics/financial-services-plugins, MIT). Body text is kept verbatim; a
JARVIS preamble is prepended that maps data needs to JARVIS's own tools and
applies CLAUDE.md's research rules.
"""
import re
import sys
from pathlib import Path

SRC = Path(r"C:\Users\you\jarvis\external\finrobot\finrobot_desktop\skills")
DST = Path(r"C:\Users\you\jarvis\.claude\skills")

TAG = "Adapted for JARVIS from Anthropic's financial-services-plugins (MIT)."
SKILLS = {
    # (source dir): (description, extra note)
    "equity-research/earnings-preview": (
        "Pre-earnings brief on one US stock the operator holds or watches: what to watch, consensus against the company's own record, a scenario table and the options-implied move. Use when a company reports soon (\"preview NVDA earnings\", any earnings date inside 14 days in the pipeline catalysts or `jarvis context`).",
        "Earnings dates and consensus: Alpha Vantage EARNINGS_CALENDAR / EARNINGS_ESTIMATES or FMP, labelled \"consensus (source, date)\". Implied move: option data is an input only (CLAUDE.md, broker reality); say UNKNOWN if no chain was read this session."),
    "equity-research/earnings-analysis": (
        "Post-earnings analysis of one US stock after it reports: results against consensus and against the company's own history, guidance, what changed in the thesis. Use when a held or watched company has just reported (\"how was MU's quarter\", an 8-K item 2.02 in `jarvis context`).",
        "Reported figures come from the 8-K/10-Q via `jarvis fundamentals SYM` and `jarvis context SYM` (item 2.02); the call transcript from Alpha Vantage EARNINGS_CALL_TRANSCRIPT. A press-release figure not yet in XBRL is quoted from the retrieved document with its URL."),
    "equity-research/catalyst-calendar": (
        "Catalyst calendar for the operator's holdings and watchlist: earnings, filings, macro releases and company events in the coming weeks, each dated and sourced. Use for \"what's coming up for my stocks\", \"catalysts this month\" or before sizing a swing trade's holding window.",
        "Start from `jarvis context SYMS` and `data/live/catalysts.jsonl` (the 600 s catalyst_watch job) plus the pipeline report's 14-day catalysts; add earnings dates from Alpha Vantage/FMP and macro dates from FRED release calendars. A date from a news feed alone is UNVERIFIED."),
    "equity-research/idea-generation": (
        "Thematic idea sourcing: turn a theme or question (\"AI power demand\", \"who benefits from lower rates\") into a list of candidate US tickers with the reason each belongs. Always hands the names to the jarvis-screen skill (`jarvis pipeline --include ...`); never answers \"what should I buy\" on its own.",
        "This skill only proposes candidates. Ranking, valuation and any portfolio come from jarvis-screen, which is mandatory for picks (CLAUDE.md). Report the theme's evidence with sources; a theme is a hypothesis, not an edge."),
    "equity-research/initiating-coverage": (
        "Institutional-style initiation report on one US company, built in five separately verified tasks (research, model, valuation, charts, assembly). Use when the operator wants a full, deep report on a company rather than a quick evaluation.",
        "Run jarvis-screen step 3 for the company first and build the note with `jarvis note new SYM`. Replace the rating and price target with the evidence verdict and the reverse-DCF implied growth (see rule 3). Charts: matplotlib (installed). The final markdown must pass `jarvis note check`."),
    "equity-research/model-update": (
        "Update an existing research note or model for one company after new information (a quarter, guidance, a filing): what changed, which assumptions move, and the revised tables. Use when a note in data/research/notes is out of date.",
        "Re-run `jarvis note new SYM` (or `jarvis value` / `jarvis fundamentals`) for today's evidence, diff it against the old note's Evidence file, and re-run `jarvis note check` on the updated note. Restated figures: keep the as-filed number for any backtest (CLAUDE.md, fundamentals gated on `filed`)."),
    "equity-research/morning-note": (
        "Morning note for the operator: overnight and pre-market moves, macro regime, news and catalysts for the holdings and watchlist, in one short read. Use for \"morning note\", \"what do I need to know today\", \"brief me before the open\".",
        "Sources: `jarvis xray --account 0001` (holdings), `jarvis context SYMS` (8-Ks, tagged news, macro regime panel), `recent_catalysts`, and live quotes from the read-only Robinhood quote tool. Headlines are summarised in your own words, each tagged CONFIRMED or UNVERIFIED as `jarvis context` reports it."),
    "equity-research/sector-overview": (
        "Sector primer: structure, drivers, key players, valuation ranges and what to watch for one US sector or industry. Use for \"give me an overview of semis\", \"how does the utilities sector work\", or before screening a sector.",
        "Sector members and valuation ranges from `jarvis screen --deep` and `jarvis value` on the leaders; industry betas and equity risk premium from Damodaran (`jarvis refdata status`). Any ranking of the sector's names goes through jarvis-screen."),
    "equity-research/thesis-tracker": (
        "Track the investment thesis of each holding: the pillars, the measurable signals that confirm or break each, and their current state. Use for \"is my thesis still intact on X\", \"review my holdings' theses\", or after news on a held name.",
        "Holdings from `jarvis xray --account 0001` and `jarvis holdings --account 0001`; signals from `jarvis fundamentals`, `jarvis context` and `jarvis value`. A broken pillar is reported to the operator as analysis, never as a sell instruction."),
    "financial-analysis/dcf-model": (
        "Forward discounted-cash-flow model of one US company, with WACC build, scenarios and a sensitivity grid. Use when the operator asks for a DCF; always shown beside JARVIS's reverse DCF (`jarvis value SYM`), never instead of it.",
        "Inputs: financials from `jarvis fundamentals SYM` (SEC, gated on `filed`), ERP and industry beta from Damodaran (`jarvis refdata`), risk-free rate from FRED. Output is \"value under stated assumptions\", shown as a range across the grid with every assumption printed, never a price target (rule 3). Build the model in Excel with openpyxl (installed), saved in data/research/notes/, and give the key tables in markdown too."),
    "financial-analysis/comps-analysis": (
        "Comparable-company analysis for one US stock: choosing the peer set, the multiples table, and where the company sits in it. Use for \"how does X trade against peers\", \"comps for X\".",
        "Peers and multiples from `jarvis value SYM` (its comps block) and `jarvis screen --deep`; non-USD filers lose market-cap ratios under the currency guard (jarvis/apex/filers.py). FactSet/CapIQ fields the skill names are UNKNOWN here.  Excel output with openpyxl (installed) is fine; give the table in markdown as well."),
    "financial-analysis/competitive-analysis": (
        "Competitive landscape of one company: market structure, competitors, positioning, moats and threats, with evidence. Use for \"who competes with X\", \"how strong is X's moat\".",
        "Company and competitor facts from 10-K Item 1 and Item 1A (SEC EDGAR) and `jarvis fundamentals`; market-share figures need a cited source or are UNKNOWN. No PowerPoint: produce markdown."),
    "financial-analysis/3-statement-model": (
        "Linked three-statement model (income statement, balance sheet, cash flow) for one US company, historical plus projection. Use when the operator asks for a full financial model of a company.",
        "Historical statements from SEC XBRL via `jarvis fundamentals SYM`, every line with its filing date; projections are labelled assumptions. Build it in Excel with openpyxl (installed), saved in data/research/notes/, with the balance-sheet check shown in markdown too."),
    "wealth-management/portfolio-rebalance": (
        "Rebalancing mechanics for the operator's real accounts: drift against target weights, trades needed, tax and cost impact. Use AFTER jarvis-screen has produced target weights, or when the operator gives their own targets (\"how far am I from my targets\").",
        "Targets come from jarvis-screen (`jarvis optimize` / `jarvis pipeline`) or from the operator, never invented here. Current book from `jarvis xray --account 0001`. The output is a list for the operator to review and place by hand: JARVIS places no orders and this skill never calls a broker write tool."),
    "wealth-management/tax-loss-harvesting": (
        "Tax-loss harvesting review of the operator's taxable holdings: positions at a loss, wash-sale windows, and replacement candidates that are not substantially identical. Use for \"any tax losses to harvest\", \"can I sell X at a loss\".",
        "Positions and lots from `jarvis xray --account 0001` and the web app's wash-sale check (/api/tax, Real money page); recent buys from Robinhood order history (read-only). Not tax advice: name what was not checked (other accounts, a spouse's accounts, IRAs) since they can trigger a wash sale too."),
}

PREAMBLE = """# JARVIS rules for this skill (read first; they override the text below)

{tag} The workflow below is upstream's, unchanged. Where it conflicts with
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

**For this skill:** {extra}

---

"""


def body_of(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip("\n")
    return text


def main() -> int:
    for src, (desc, extra) in SKILLS.items():
        name = "fsi-" + src.split("/")[1]
        text = (SRC / src / "SKILL.md").read_text(encoding="utf-8")
        out = DST / name
        out.mkdir(parents=True, exist_ok=True)
        quoted = (desc + " " + TAG).replace("'", "''")  # YAML single-quoted scalar
        fm = f"---\nname: {name}\ndescription: '{quoted}'\n---\n\n"
        (out / "SKILL.md").write_text(fm + PREAMBLE.format(tag=TAG, extra=extra) + body_of(text),
                                      encoding="utf-8", newline="\n")
        print(f"{name:32s} {len(text):6d} chars upstream")
    return 0


if __name__ == "__main__":
    sys.exit(main())
