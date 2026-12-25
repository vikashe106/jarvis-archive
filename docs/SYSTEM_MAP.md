# JARVIS system map

**The one picture both machines work from.** If a README, a chat summary or a
memory disagrees with this file, this file is checked against the code and the
disagreement is fixed in one of them. Rules for what wins are at the bottom.

Last reconciled: 2026-12-10 (Windows desktop, from the repo at `f75bb3f` plus this change).

---

## 1. What JARVIS is

One repository, **two front ends** that share a data layer:

| | `mac/` (the tools) | `jarvis/` (the package) |
|---|---|---|
| What it is | ~55 flat scripts: scan, evaluate, propose, journal. Driven by Claude Code on the Mac. | The structured system: providers, risk, pipeline gates, APEX sizing, execution engine, scheduler, MCP server. |
| Typical entry | `terminal.py`, `evaluate_stock.py`, `trade_proposal.py` | `jarvis.cmd pipeline / xray / value`, MCP tools `mcp__jarvis__*` |
| Data | yfinance, Alpha Vantage, EDGAR by default | EODHD (paid), Tiingo (free tier), FRED, SEC, Finnhub, Marketaux, GDELT, the free stack |
| Where it joins | `mac/jarvis_bridge.py`: when the `jarvis` package and its data folder are present (the desktop), the Mac tools read the Tiingo bar store and SEC filing cache instead of yfinance. On a Mac without them it returns "not available" and the old source is used. |
| Tests | `mac/tests` (run from inside `mac/`) | `tests/` (`pytest` from the repo root) |

Same system, same rules (`CLAUDE.md`), different amounts of machinery. Neither
side is "the real one".

### Data sources: all of them, in tiers (operator decision, 2026-12-10)

| Tier | Sources | Used for |
|---|---|---|
| Primary history | EODHD (paid); Tiingo free tier as extra data | Daily bars, delisted names, splits, dividends |
| Primary facts | SEC EDGAR, FRED/ALFRED | Filings, insider forms, macro with point-in-time vintages |
| Corroboration | Finnhub, Marketaux, GDELT, Alpha Vantage, FMP, Twelve Data, Massive, Alpaca | News, estimates, bar fallbacks, cross-checks |
| Unofficial | yfinance | The Mac's default feed and an extra cross-check |
| Broker | Robinhood MCP, read-only | Positions and quotes at decision time |

More sources are better because they can be compared. The rules for that are
in `CLAUDE.md`, "Data stack": disagreements are reported, not averaged away;
every figure carries a source and date; yfinance is never the only source of a
quoted or sized number; point-in-time and currency guards apply to all of them.

## 2. The daily flow, and who implements each step

```mermaid
flowchart TD
  subgraph IN[Inputs]
    A1[Live account<br/>Robinhood MCP, read-only]
    A2[Price data<br/>Tiingo / EODHD, or yfinance fallback]
    A3[Fundamentals<br/>SEC EDGAR]
  end
  A1 --> R1
  A2 --> R1
  A3 --> R1
  R1[1 Market regime<br/>mac: market_bias, regime<br/>jarvis: core/regime, FRED panel]
  R1 --> R2[2 Universe scan<br/>mac: swing_scanner, universe<br/>jarvis: screen, ~1,400 names]
  R2 --> R3[3 Stock deep-dive<br/>mac: evaluate_stock<br/>jarvis: value, fundamentals, benford]
  R3 --> R4[4 Trade proposal<br/>mac: trade_proposal<br/>jarvis: decision/ + pipeline gates]
  R4 --> R5[5 Portfolio construction<br/>mac: markowitz_optimizer<br/>jarvis: optimize, apex/sizing]
  R5 --> R6[6 Risk and data integrity<br/>mac: open_risk, stress_test, circuit_breaker<br/>jarvis: RiskManager, StaleDataError]
  R6 --> R7[7 Decision memo<br/>mac: terminal.py<br/>jarvis: pipeline report + fabrication check]
  R7 --> R8{{8 Execution gate<br/>operator confirms by hand}}
  R8 --> R9[9 Journal and review<br/>swing_journal, research_ledger]
  R9 -.-> R2
  V[Any layer can veto:<br/>no edge = hold, stale = reject,<br/>over cap = resize, weak R:R = drop]
  V -.- R6
```

The veto rail is real code on both sides: `RiskManager` has unconditional veto
in `jarvis/`, and `circuit_breaker` plus the approval block in `mac/`. "No
trade" is a correct output.

## 3. The research track (separate from the daily flow)

```mermaid
flowchart LR
  H1[Pre-register hypothesis<br/>hypothesis_registry.jsonl] --> H2[Test net of costs<br/>21.6 bps round trip]
  H2 --> H3[Challenge<br/>placebo, multiple-testing correction,<br/>effective sample size]
  H3 --> H4[Record verdict<br/>research_ledger.jsonl<br/>rejections kept]
  H4 --> H5[Adopted?<br/>zero signals adopted so far]
```

An idea earns shadow trading, not capital, until it passes the five tests in
`docs/WHAT_WE_FOUND.md`. Research tools never place orders.

## 4. Safety rails (apply to both stacks)

- Orders: only the Execution Engine may submit, and only the operator promotes
  strategies or turns autonomy on. `AUTONOMOUS_TRADING_ENABLED=false` is the default.
- Account ••••0001 is read-only; ••••0002 is the only tradable one, and it is long-only.
- An LLM response never becomes an executable order.
- Secrets are never printed, logged or committed.

Full list: `CLAUDE.md`, "Safety invariants".

## 5. Standing research verdicts (answer the same on every machine)

Source: operator, 2026-12-10, from the Mac's research. The matching
`research_ledger.jsonl` and test files should be cross-checked on the next pass.

- **Insider buying is not tradable.** Buys of $100k or more pass the
  pre-registered 2023+ out-of-sample test only when entered at the filing-date
  close (+0.91%, p=0.003). That entry has look-ahead (Form 4s can be filed after
  the close). Next-session entry gives −0.94% (p=0.999). Any insider study must
  enter at the next session. Insider buying stays a watchlist tag.
- Two book rules were tested and failed: breadth confirmation and the ADX
  trend filter. News reaction and AAII sentiment extremes are untested for lack of data.
- EODHD data quirks: close is raw but volume is split-adjusted; 999999.9999 is a
  placeholder, not a price; old listings of reused tickers are stored as `XXX_old`;
  unpriced insider-event coverage went from 62% to 96%.
- **Zero signals are adopted.** Every trade proposal says "process, not proven edge".

## 6. Contradictions found and resolved (2026-12-10)

| Topic | Before | Now |
|---|---|---|
| Paid providers | `CLAUDE.md`: "Tiingo is the only paid provider; do not add paid providers". `docs/EXTERNAL_TOOLS.md` listed EODHD as out of scope. `NEXT.md` said Tiingo was cancelled. | Operator, 2026-12-10: Tiingo's paid plan is cancelled, its free tier stays in use; EODHD is the one paid provider. A further purchase needs `docs/FUTURE_DATA_GAPS.md`. |
| Webull | Mac README: retired. `docs/CAPABILITIES.md`, `docs/PAPER_TRADING.md`, `docs/WEB_APP.md`: live paper book. | Operator, 2026-12-10: retired. Those docs carry a retirement note. Scheduled jobs for it are still present on the desktop (section 7). |
| Universe | "S&P 1500" (Mac) vs "about 1,400" (`jarvis`) | Measured 2026-12-10: Mac S&P 1500 loader 1,501 names; `jarvis` screen 1,449; 1,112 in both, 389 Mac only, 337 `jarvis` only. Different by design: index membership vs a liquidity filter. |
| Data defaults | Mac: yfinance / Alpha Vantage. `CLAUDE.md`: Tiingo. | All are in use; `CLAUDE.md` now lists every source and the rules for combining them. |
| MCP servers | Two servers both named `jarvis` (18 and 16 tools); the Mac one needed `mcp` 1.x while `requirements.txt` pins `mcp>=2.3` | One server, `jarvis/mcp_server.py`, serves all 34 read-only tools on both machines. Setup: `docs/MCP_SETUP.md`. |
| Mac tests on Windows | Tests assumed the Mac's home-folder layout and cp1252 files | Paths come from the test file's location; reads are UTF-8. 564 pass here; `test_jarvis_sync.py` stays Mac-only (`fcntl`). |
| Requirements | `yfinance`, `defusedxml` installed by hand, not listed | Added to `requirements-research.txt`. |

## 7. Open items

1. **Webull scheduled jobs.** Webull is retired, but these Windows scheduled tasks still exist on the desktop: `JARVIS paper trade`, `JARVIS paper trade AI`, `JARVIS paper snapshot`, `JARVIS paper review` (Ready) and `JARVIS paper live` (Running; it appears to serve the web app). The weekly paper review still ran on 2026-12-04. Decision needed: which of them to disable.
2. **Research ledger.** Two different files carry this name. The `jarvis/` side appends to `research_ledger.jsonl` at the repo root (committed, 58 entries on 2026-12-10, read by the web app and the signal lab). The Mac's `final_exam_backtest.py` appends to `~/research_ledger.jsonl` in the Mac's home folder, which is not in git. Recommended rule: the repo-root file is canonical, and the Mac's entries get merged into it once. Needs the Mac's file, which I cannot see from the desktop.
3. **Universe.** Not a conflict to fix: the Mac scans the S&P 1500 and the `jarvis` screen applies a liquidity filter, and the overlap is measured (section 6). A decision is whether they should converge on one list.
4. **Accounts.** Confirm which account is funded.
5. **Mac keys.** Each machine has its own `.env`, never synced. The Mac's EODHD run implies it has a key; not verified from here.

## 8. How a change reaches both machines

| Direction | Mechanism | State on the desktop |
|---|---|---|
| Mac → GitHub (`mac/` files) | `mac/jarvis_sync.py`, a Claude Code Stop hook on the Mac; opens a PR, tests must pass | Mac-only (uses `fcntl`) |
| Desktop → GitHub | `scripts/jarvis_autopush.py --install-hook` | **Not installed** (opt-in) |
| GitHub → desktop | `git pull --rebase origin main` | Manual |
| Docs | This file is edited on either side and goes through the same path | — |

**Not synced, by design:** each machine's `.env` (keys) and each Claude's private
memory. Anything both machines must know goes into the repo, not into a chat or a
memory file. A memory note is a pointer to the repo, never the only copy.

## 9. What wins when sources disagree

1. `CLAUDE.md` safety invariants.
2. Code and tests (a stale doc loses to the code).
3. `research_ledger.jsonl` and `docs/WHAT_WE_FOUND.md` for research verdicts.
4. This file for structure; `mac/README.md` for how to prompt the Mac tools.
5. Dated documents (reviews, prompts, strategy reviews) are snapshots and lose to current files.
6. Anything remembered in a chat is a hint, never a source.

**When you change how something works, update this file in the same commit.**

## 10. Where to look

| Question | File |
|---|---|
| Rules and invariants | `CLAUDE.md`, `AGENTS.md` |
| What the research found | `docs/WHAT_WE_FOUND.md`, `docs/RESEARCH_FINDINGS.md` |
| Current task and state | `CURRENT_TASK.md`, `PROJECT_STATE.md` |
| Broker facts | `docs/ROBINHOOD_CAPABILITIES.md` |
| Data providers | `DATA_CATALOG.md`, `docs/FUTURE_DATA_GAPS.md` |
| Mac tool guide and prompts | `mac/README.md` |
| Web app | `docs/WEB_APP.md` |
