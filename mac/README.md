# JARVIS — Personal Quant Trading & Research Terminal

*Owner: owner · Manual last updated: 2026-12-09 (broker: Robinhood; Webull retired 2026-11-29)*

> Where these tools sit in the whole project, and where this README and the
> `jarvis/` package disagree: [../docs/SYSTEM_MAP.md](../docs/SYSTEM_MAP.md).

Jarvis is a ~55-module Python research-and-execution stack for swing trading and
investing, orchestrated through Claude Code. This README is both the **system map**
(what exists and why) and the **prompting guide** (how to ask Claude to drive it
so you get the best answers).

> **Read this first — the one idea that governs everything:**
> Jarvis's edge is **stock *selection* with defined risk**, not market *timing*.
> Its own `market_bias.py` reports swing-timing alpha ≈ 0 in bull regimes. So you
> prompt it to find **asymmetry, catalysts, and controlled downside** — and you
> *let it say "no trade."* A "hold / no edge" answer is the system working, not failing.

---

## Table of contents
1. [What Jarvis is (and isn't)](#1-what-jarvis-is-and-isnt)
2. [How we got here: allocator → today](#2-how-we-got-here)
3. [The three layers + module index](#3-the-three-layers--module-index)
4. [The honest-verdict ledger (what NOT to ask Jarvis to fake)](#4-the-honest-verdict-ledger)
5. [The five golden rules of prompting](#5-the-five-golden-rules-of-prompting)
6. [Prompt skeleton](#6-prompt-skeleton)
7. [Workflow playbooks + templates](#7-workflow-playbooks--templates)
8. [Risk profiles](#8-risk-profiles)
9. [Universe-breadth control](#9-universe-breadth-control)
10. [Verification prompts (how to trust output)](#10-verification-prompts)
11. [Safety & the execution gate](#11-safety--the-execution-gate)
12. [Power-user moves](#12-power-user-moves)
13. [Anti-patterns](#13-anti-patterns)
14. [Cheat sheet](#14-cheat-sheet)
15. [Artifact & file index](#15-artifact--file-index)

---

## 1. What Jarvis is (and isn't)

| Jarvis IS | Jarvis is NOT |
|---|---|
| A disciplined analyst with **veto power** | An oracle that "calls the market" |
| A selection + risk-sizing engine | A timing system (timing alpha ≈ 0 in bull) |
| Honest about no-edge / data gaps | A hype machine that forces trades |
| Gated: **no order without your phrase** | Autonomous — it never self-executes |
| Live-data driven (rejects stale/artifacts) | Backtest-as-forecast |

---

## 2. How we got here

A compressed timeline of what we built (the "whole package"):

- **Allocator era (Summer-2026 project).** Robinhood/Roth target-weight allocation,
  `markowitz_optimizer.py` (Ledoit-Wolf + Bayes-Stein), `weekly_update.py`,
  Monte-Carlo, a Streamlit dashboard. Goal: long-term allocation.
- **Swing pivot (2026-06-10).** Reframed from allocator → **swing-trading research
  terminal**: `swing_scanner`, `trade_proposal`, `open_risk`, `swing_config`
  profiles, the gate hierarchy.
- **Edge research (2026-06-13).** `edge_research.py`, honest stats. Findings: GRACE =
  standing edge; conviction sizing = safe leverage; trailing stop = regime-dependent
  *risk* tool (NOT a return enhancer).
- **Edge sprint + studies (2026-06-14).** Insider open-market buying studied to
  destruction (`insider_signal`, `insider_edge_study2`, `insider_verdict`). PEAD
  tested. Verdict: see §4.
- **Webull integration (2026-06-14, since retired — see below).** Webull OpenAPI MCP connected; `webull_adapter.py`
  normalizers; account-state + execution validated **live** (fractional ✅, preview ✅,
  $0 fees). Market data is gated → **prices stay on yfinance/AV/EDGAR**.
- **Daily decision stack (2026-06-14).** `terminal.py` orchestrator + `daily_state.py`
  + `research_governance.py` + `core_overlay_sim.py` + `performance_decomposition.py`.
  Firm-style "hold / reallocate / how much into X" memo.
- **First live execution-ready plan (2026-06-14 PM).** Broad scan (~640 names)
  → small Webull basket → Markowitz overlay →
  Webull previews → journaled proposed orders → `webull_morning_recheck.py` +
  launchd scheduler for the Monday open. **Jarvis became end-to-end: research →
  decision → gated execution.**
- **Full-market discovery (2026-07-23).** S&P 1500 universe + fundamental
  pre-screen nightly batch (see §9).
- **Webull retired (2026-11-29).** Robinhood is now the only broker. The Webull
  MCP, its allow rules, and the Webull launchd jobs (morning recheck, paper
  trader) were removed/unloaded. The `webull_*.py` modules are still in the repo
  but unused.
- **Research queue (2026-12-08).** `research_queue.py` decides which *research*
  to do next (DORADO block calculator). It allocates effort only; it never sizes
  or adopts a trade.

---

## 3. The three layers + module index

Good prompting respects the seams between these layers (they have different sources of truth):

```
RESEARCH  (yfinance / Alpha Vantage / EDGAR; on the desktop also Tiingo, EODHD, FRED via jarvis_bridge)
DECISION  (your *.py modules + risk profiles)
EXECUTION (Robinhood MCP ONLY — lives inside Claude Code)
```

**Research / scan** — `market_bias` · `swing_scanner` (`--sp500`) · `swing_catalysts`
· `swing_indicators` · `swing_config` · `sector_resolver` · `universe` · `market_context` · `regime`

**Signals / edge** — `insider_signal` · `earnings_revision_engine` · `edge_research`
· `edge_lab` · `edge_stats` · `cross_sectional_alpha` · `insider_verdict` · `pead_study`
· `research_queue` (what to research next — effort only, never sizing)

**Valuation** — `evaluate_stock` (full-stack entry point) · `valuation` · `dcf` · `fundamentals`

**Sector-aware analysis** — `business_profile` classifies each name by business
archetype (clinical biotech / pharma / bank / insurer / mortgage REIT / broker-lender /
equity REIT / general) and switches off analyses that are invalid for it (no FCF DCF
for banks, REITs or clinical biotech). `sector_lenses` then runs only the lenses that
apply: `biotech_pipeline` (DORADO: ClinicalTrials.gov pipeline, correlated
P(≥1 approval), lead-readout contagion, EV per expected approval, cash runway) ·
book value vs ROE (justified P/B, implied ROE) · REIT FFO proxy · `tech_lenses`:
software (Rule of 40 before AND after stock-based pay, net dilution, EV/revenue per
point of growth) and the semiconductor cycle (inventory days, inventory vs sales,
gross margin and capex intensity vs the company's own history). Context only —
never an entry trigger or a size input. HIMS is "Drug Manufacturers" on yfinance
but R&D is ~5% of revenue, so it correctly gets no pipeline analysis.

**Decision / proposal** — `trade_proposal` · `terminal` · `daily_state` ·
`research_governance` · `core_overlay_sim` · `position_review` · `swing_alerts` ·
`swing_outcomes` · `swing_calibration` · `swing_journal`

**Risk / portfolio** — `open_risk` · `portfolio_risk_report` · `stress_test` ·
`markowitz_optimizer` · `circuit_breaker` · `cost_model` · `benchmark_attribution` ·
`performance_decomposition` · `tax_lots` · `pnl_state` · `sandbox_risk`

**Execution** — `sandbox_executor` (pre-checks + approval block) · Robinhood MCP
(`review_equity_order` → `place_equity_order`) · `price_source`
*(note: `price_source.current_price` still tries the now-dormant Webull feed
first, then falls back to yfinance ~15-min delayed, and labels which answered)*

**Retired (in repo, unused)** — all `webull_*.py` modules (adapter, SDK
provider/execution, market data, universe scan, morning recheck, …) ·
`paper_trader` / `paper_broker` (depended on Webull quotes)

**Backtest** — `swing_backtest` · `backtest_strategies` · `final_exam_backtest` ·
`portfolio_sim` · `monte_carlo_summer`

**Config / state** — `investing_config` · `swing_config` · `config_audit` · `aggressive_growth`

---

## 4. The honest-verdict ledger

These are settled findings. **Don't ask Jarvis to pretend otherwise** — and if an
answer contradicts one, push back.

| Claim | Verdict | Implication for prompting |
|---|---|---|
| Insider open-market buying | **REJECTED as tradable** (costs + 38% unpriceable gap) | Use as a *watchlist tag / context only*, never a trigger or sizing input |
| PEAD / earnings drift | **Dead** (p ≥ 0.24) | Don't size on "post-earnings momentum" |
| Swing *timing* alpha (bull regime) | ≈ **0** | Prompt for selection, not market calls |
| Trailing stop | Regime-dependent **risk** tool, not a return enhancer | Frame as protection, not alpha |
| GRACE | **Standing edge** (positive both halves) | Legit to lean on |
| Conviction sizing | **Safe leverage** | OK to use |
| Backtest Sharpe / "expected return" | **Trailing, not a forecast** | Always ask trailing-vs-forward |
| SGOV technical signals | **Noise** | Don't read RSI/trend on short-Treasuries |

---

## 5. The five golden rules of prompting

1. **Grant veto power explicitly** — *"any layer can veto; don't force a trade."*
2. **Demand live data + freshness** — *"use live data, show timestamps, reject stale/artifacts."* (This caught the SNDK $1,980 glitch.)
3. **Make it show the math** — *"show R:R, stop distance, $-risk, and why."*
4. **Set the risk envelope up front** — bankroll, max $/trade, max total, profile.
5. **Keep the execution gate sacred** — orders only on the exact phrase, no exceptions.

---

## 6. Prompt skeleton

Fill **OBJECTIVE + RISK + SAFETY** every time; add the rest as stakes rise.

```
OBJECTIVE: [the decision you need]
CONTEXT:   [account, bankroll, tolerance, constraints]
UNIVERSE:  [breadth — "S&P 500 + my watchlist", not "a few names"]
RULES:     [liquidity, no-chase, min R:R, earnings rules]
RISK:      [profile, max loss/trade, max total loss, max concentration]
TOOLS:     [module names you want used]
HIERARCHY: [gate order; "any layer can veto"]
OUTPUT:    [exact sections you want back]
SAFETY:    [confirmation phrase; no autonomous execution]
```

---

## 7. Workflow playbooks + templates

### A) Daily decision — "what do I do today"
> *"Run the daily decision stack on my live Robinhood state — regime, drift, risk
> budget. One honest memo: hold, rebalance, or deploy. No trade unless real edge."*
Hits `terminal.py → daily_state → regime/risk/drift`.

### B) Morning trade plan
> *"Build a [profile] $X Robinhood basket for the open. Broad universe, more stocks
> than ETFs, not just mega-caps. Full hierarchy, any layer can veto. Give me ranked
> candidates → final 3–5 → Markowitz overlay → per-stock stops/targets → Robinhood
> order reviews → approval block. Don't force a trade."*

### C) Evaluate one stock (deep)
> *"Evaluate TICKER with the full stack — `evaluate_stock.py`: regime, fundamentals,
> DCF, revisions, insider, swing, risk. Buy? entry/stop/invalidation?"*
**Always the full stack, never a subset.**

### D) Weekly review
> *"Weekly update: pull live state, run `portfolio_risk_report` + `stress_test` +
> `performance_decomposition`. Show the benchmark gap split into cash-drag /
> selection / cost."*

### E) Edge research / "is this real"
> *"Stress-test this signal with `edge_research`/`edge_stats`: cluster-bootstrap p,
> both-halves stability, costs, survivorship. Proven edge or watchlist tag?"*

### F) Execute (only after a plan exists)
> Claude shows the `sandbox_executor` approval block → you reply with an explicit
> approval (*"execute"*, *"approved"*, *"place it"*, *"confirm"*) ← the ONLY trigger.
> Any other reply = cancel.

### G) Conviction check (between the plan and the approval)
> *"Run the conviction check on NVDA: reason …, wrong if …, variant view …, I feel calm, planned last night."*
> `conviction_check.py TICKER --reason --invalidation [--variant] [--signals] [--feel] [--planned]`
> runs the books' pre-trade checklist on the live `trade_proposal`. It returns GROUNDED / SHAKY (half size) /
> NOT GROUNDED (size 0). It can only shrink a trade, and it says plainly when no signal behind the trade has
> passed the gate. `--review` audits your last 20 checks for discipline, not edge.
> The knowledge bank behind it is `trading_wisdom.py`: 44 lessons from *Trading in the Zone*, *Market Wizards*
> and Murphy's *Technical Analysis of the Financial Markets*. Each lesson is labelled rule / tested_mixed /
> untested / contradicted / context. `python trading_wisdom.py [theme | --search X | --hypotheses]`.

---

## 8. Risk profiles (`swing_config.py`)

| Profile | Max pos | # | Total risk | Use when |
|---|---|---|---|---|
| `conservative_swing` | 10% | 3 | 2% | preserving capital |
| `balanced_swing` *(default)* | 15% | 4 | 3% | normal |
| `aggressive_swing` | 20% | 5 | 5% | leaning in |
| `high_upside_momentum` | 25% | 6 | 6% | max upside |
| `speculative_sandbox` | 100% | ∞ | 100% | the tiny sandbox acct ONLY |

Name it explicitly: *"use `high_upside_momentum`."*

---

## 9. Universe-breadth control

The biggest quality lever — say which:
- `"my watchlist"` → ~150 higher-beta names, fast (focused `scan_market`)
- `"--sp500"` → 503 large/mid-caps (focused `scan_market`)
- `"S&P 500 + my watchlist"` → widest focused list (~640)
- **Full-market discovery** → the S&P 1500 (500+400+600, ~1,450 investable names
  after price>$5 / ADV>$10M filters), via the nightly batch. This is how Jarvis
  *discovers* names it doesn't already follow, not just ranks a list.

### Full-universe discovery scan (2026-07-23)
- `universe.py build_universe()` / `refresh_universe()` — constructs
  `data/universe.json` (S&P 1500 union → hard liquidity filters, logs what each
  filter removed; warns loudly if constituents are >100 days old).
- `run_universe_scan.py` — the NIGHTLY batch. Pipeline order is set by the honest
  ledger: **universe → fundamental pre-screen (ALL names) → top 100 → swing setup
  score → ranked cache**. Fundamentals drive the rank (valuation + revision
  breadth + quality); the setup score is only the entry-lens tiebreaker.
  - `python3 run_universe_scan.py --dry-run` → samples 25, prints the estimated
    API calls + runtime for the full run BEFORE you commit (~1,450 free yfinance
    fetches, ~15 min).
  - `python3 run_universe_scan.py` → full run, writes `data/universe_scan_cache.json`
    + prints the top 25.
  - Config (thresholds, weights, chunk/sleep/retry) lives in `scanner_config.py`
    — no magic numbers.
- `scan_universe(min_score, sector, top_n)` MCP tool — reads the CACHED batch,
  **never scans live in-conversation**, reports cache age, labels >24h STALE.
  Ranked by pre-screen, filterable by score/sector.
- **No-fabrication rule enforced:** a name with missing fundamentals is reported
  `unrankable` with the reason, never a silently computed score.
- **Honesty limit:** still no true microcap/Russell-2000 loader — the S&P 1500 is
  the investable floor (its ~$1B smallcap membership floor is a feature, not a gap).

---

## 10. Verification prompts

- *"Timestamp on every quote? anything stale?"*
- *"Any price that looks like a data artifact?"*
- *"Is that return trailing or forward?"* (never accept backtest-as-forecast)
- *"Proven edge or watchlist tag?"*
- *"Show sector + correlation exposure before I approve."*

---

## 11. Safety & the execution gate

- **Broker:** Robinhood, via the `robinhood-trading` MCP (Claude Code) and the
  claude.ai Robinhood connector. Webull is retired — don't re-auth it or use it
  as a price source.
- **Account:** the Robinhood **agentic** cash account (`RH_SANDBOX_ACCOUNT` in
  `~/.jarvis.env`). It is the **only** account that ever receives an order; the
  main taxable account is rejected by the MCP and must never be attempted.
- **Order flow:** `trade_proposal.py` → `sandbox_executor.pre_check()` (catches
  stop ≥ entry, size > buying power, R:R below profile min) → Robinhood
  `review_equity_order` (simulated cost + pre-trade alerts) → approval block →
  **your explicit approval** → `place_equity_order` → log to `~/swing_journal.csv`.
  Any reply that isn't a clear approval cancels.
- **Stops:** whole-share **limit** entries get a separate GTC `stop_market`
  after the fill. **Fractional** entries are market orders (regular hours only)
  and their stop is **monitored only** — no broker-side stop; sell manually.
- **Jarvis never self-executes.** Every order needs your approval in chat.
- API keys and account numbers live in `~/.jarvis.env`, **never** in memory or this repo.

---

## 12. Power-user moves

- **Parallelize:** broad scans, tests, and signal pulls run in the background at once
  — ask for the plan and let them stream results.
- **Schedule:** launchd jobs for read-only rechecks/reports. (The Webull Monday
  recheck and paper-trader jobs were unloaded 2026-11-29; their plists are parked
  in `~/Library/LaunchAgents.disabled/`.)
- **Compare scenarios:** *"Show the basket two ways — `high_upside_momentum` vs
  `balanced` — side by side with the risk delta."*
- **Use memory:** *"Remember X"* persists across sessions (e.g., HIMS is a deliberate
  GLP-1 hold, not drift).
- **Subagents** *(only when you ask):* *"Use a subagent to research X."*

---

## 13. Anti-patterns

| Don't | Do instead |
|---|---|
| "What should I buy?" | "...with $X, max $Y risk/trade, this profile" |
| "Scan a few names" | "Scan S&P 500 + my watchlist" |
| "Just buy the top one" | "Full hierarchy; any layer can veto" |
| Treat "expected return" as a promise | Ask trailing-vs-forward |
| Evaluate on one metric | `evaluate_stock.py` full stack |
| Approve without sector/correlation | Demand the risk summary first |
| Relax the approval step "just once" | Keep the gate absolute |

---

## 14. Cheat sheet

```
DAILY:    "Run the daily decision stack on live Robinhood state. Honest memo. No trade w/o edge."
PLAN:     "Build a [profile] $X open basket. S&P500+watchlist. Full hierarchy, can veto.
           Ranked → final 3-5 → Markowitz → per-stock stops/targets → order reviews → approval block."
ONE NAME: "evaluate_stock.py TICKER — full stack. Buy? entry/stop/invalidation?"
WEEKLY:   "Weekly update: risk report + stress test + perf decomposition (cash/selection/cost)."
EDGE:     "Stress-test this signal: bootstrap p, both halves, costs, survivorship. Real or tag?"
VERIFY:   "Timestamps? stale? artifacts? trailing or forward? proven edge or tag?"
EXECUTE:  explicit approval of the shown approval block   ← the ONLY thing that places orders
ABORT:    anything other than a clear approval = nothing happens
```

---

## 15. Artifact & file index

| Path | What |
|---|---|
| `terminal.py` | main orchestrator (daily decision stack) |
| `evaluate_stock.py` | full-stack single-name evaluation |
| `swing_scanner.py` | broad scanner (`--sp500`) |
| `trade_proposal.py` | per-name entry/stop/target + sizing |
| `markowitz_optimizer.py` | allocation overlay (Ledoit-Wolf) |
| `sandbox_executor.py` | pre-execution checks + approval block (Robinhood) |
| `research_queue.py` · `~/.research_queue.json` | what to research next (effort only) |
| `run_universe_scan.py` · `data/universe_scan_cache.json` | nightly S&P 1500 discovery scan |
| `~/swing_journal.csv` | every proposal, taken or not |
| `~/.decision_journal.csv` · `~/.weekly_state.json` | decision + state journals |
| `~/.jarvis.env` | API keys + account IDs (never committed) |
| `webull_*.py` · `~/.webull_*` files | **retired** (Webull removed 2026-11-29) |
| `~/.claude/.../memory/MEMORY.md` | cross-session memory index |

---

*The meta-principle: treat Jarvis as a disciplined analyst that is allowed to say no.
Give it the objective, the risk envelope, and the universe; demand the math and the
data provenance; keep the execution trigger in your hands alone.*

## Running on the Windows host

    mac\evaluate.cmd TICKER [BANKROLL] [PROFILE]

`mac/win_run.py` points the home folder at `C:\Users\you\jarvis\data\mac`, so
caches and state files (price cache, insider cache, swing journal, P&L state)
land there instead of `C:\Users\you`. It loads only research API keys from
the PC's `.env`, never broker credentials, and runs only read-only research
modules. The Webull executor, the Robinhood sandbox executor and the paper
broker loop are refused by name. Needs `yfinance` and `defusedxml` in the venv.
