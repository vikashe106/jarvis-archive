# External tools directory

`external/awesome-investing-tools` is a git submodule pointing at
[Jera-Value/awesome-investing-tools-and-software-directory](https://github.com/Jera-Value/awesome-investing-tools-and-software-directory),
pinned at commit `270d6e1` (catalog refreshed 2026-08-15, 361 tools).

## Why a submodule and not a copy

That repository is a curated directory, not software: a README of links to
external websites and services, the same catalog as JSON
(`data/find-my-moat-tools.json`), and a script that rebuilds the README. It has
**no licence file**, so its text is all rights reserved by default. A submodule
records a pointer to the upstream commit and copies none of its text into this
repository. Nothing in it is imported, installed or executed by JARVIS.

```powershell
git submodule update --init external/awesome-investing-tools   # fetch it on a fresh clone
git -C external/awesome-investing-tools pull origin main        # move to a newer catalog
```

Moving the pin is a deliberate commit, so the catalog JARVIS refers to never
changes underneath it.

## What fits JARVIS

Screened 2026-11-29 against this project's rules (`CLAUDE.md`, Data stack):
**no new paid providers** (EODHD is the one approved paid provider; Tiingo's paid plan was cancelled 2026-12-10 and its free tier stays in use), primary sources first, and a new input is only useful
if it can be read point-in-time for a backtest. Most of the 361 entries are
brokers, paid platforms or websites without an API, and are out of scope. The
notes below are our own assessments, not the directory's descriptions.

| Tool | Free? | What it would add here | Fit |
|---|---|---|---|
| Global Factor Data (JKP factors) | yes (CC BY-NC 4.0) | **WIRED 2026-11-29** (`providers/jkp.py`, `factor_model.jkp_factor_set`): US daily, 13 themes, 1926 to 2025-12-31. Market plus the themes, kept apart from FF5+Mom because they overlap. First use: today's stock mix over 2025 showed +13.5%/yr alpha against FF5+Mom (t 1.79) and +1.8%/yr against JKP (t 0.25), explained by debt-issuance, low-leverage and low-risk themes. | Strong |
| Damodaran Online, cost of capital by sector | yes | **WIRED 2026-11-29** (`providers/damodaran.py`): the US ERP (4.46%, January 5, 2026) replaces the assumed 5%, and the discount uses the higher of the industry beta (94 industries, January 2026; SIC mapping by JARVIS, approximate) and the stock's own 2-year weekly beta. | Strong |
| Office of Financial Research (US Treasury) | yes, API | Financial stress index and funding-market data; a regime input from an official source. | Good |
| EIA Open Data | yes, API key | Natural gas, oil and power data; the main input behind CF, OVV, VST and other energy-linked names. | Good |
| BIS / ECB data portals | yes, API | Global rates, credit and FX; complements FRED for non-US exposure. | Moderate |
| CME FedWatch | site free; API is paid | Market-implied Fed path. The free page has no API, so it can be read by hand, not by JARVIS. | Manual only |
| OpenInsider | yes, no API | Form 4 aggregates. JARVIS already reads EDGAR, the primary source, so this is a cross-check at most. | Low |
| OpenBB | open source | A Python data platform; many of its providers are paid. Overlaps `providers/free_stack.py`. Worth reading for adapter ideas, not adopting wholesale. | Reference |
| Portfolio Visualizer | free tier, web | An independent check of the optimizer and X-ray numbers (correlations, efficient frontier) by hand. | Cross-check |
| Ghostfolio, Portfolio Performance | open source | Portfolio trackers; overlap the real-book and X-ray tools. | Low |
| FRED, Alpha Vantage, FMP, Finnhub | already used | Already in the data stack; nothing to add. | — |

Out of scope by policy: every other paid data vendor (Intrinio, SEC-API,
Quartr, Koyfin and similar), brokers, and anything without a way to read
historical values as they were known at the time.

## How to adopt one

Before any of these becomes an input, `docs/FUTURE_DATA_GAPS.md` needs the
entry the data policy asks for: which strategy needs it, why the current free
sources are not enough, and whether it can be read point-in-time. Then it goes
behind a provider in `jarvis/providers/`, with freshness and provenance like
the rest, and through `jarvis/datalayer.py` so every tool sees it the same way.

## AI trading-agent repositories (screened 2026-11-29)

Ten repositories from a Reddit roundup the operator supplied, checked for
licence, size, purpose and whether they place orders. JARVIS's safety
invariants decide most of it: an LLM output may never become an order, and
the operator places real orders by hand.

| Repository | Licence | Decision |
|---|---|---|
| [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) | Apache-2.0 | Submodule `external/tradingagents`, reference only. Analyst teams, a bull-versus-bear debate, a trader and a risk review: the design closest to the LLM council plus RiskManager. |
| [virattt/ai-hedge-fund](https://github.com/virattt/ai-hedge-fund) | MIT | Submodule `external/ai-hedge-fund`, reference only. Investor-persona analysts (Buffett, Munger and others); useful as checklists of what each school looks at. |
| [AI4Finance-Foundation/FinRobot](https://github.com/AI4Finance-Foundation/FinRobot) | Apache-2.0 | Submodule `external/finrobot`, reference only. Equity-research report pipeline mixing LLM reasoning with deterministic calculations, the pattern `jarvis note` follows. |
| [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) | MIT | Submodule `external/fingpt`, reference only. Finance-tuned language models for news sentiment; running them needs a GPU this PC does not have. |
| [xbtlin/ai-berkshire](https://github.com/xbtlin/ai-berkshire) | MIT | Not added (210 MB, mostly Chinese-language A-share reports). One idea taken: a Benford first-digit screen on reported financials, reimplemented as `jarvis/research/benford.py` and `jarvis benford`, credited in the module. |
| [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) | MIT | Link only. Reinforcement-learning trading research (82 MB); the research programme found no edge to train toward. |
| [HKUDS/Vibe-Trading](https://github.com/HKUDS/Vibe-Trading) | MIT | Link only. Plain-English strategy to backtest; overlaps JARVIS and ships broker integrations. |
| [HKUDS/AI-Trader](https://github.com/HKUDS/AI-Trader) | none | Excluded: no licence, so no right to use it. |
| [NoFxAiOS/nofx](https://github.com/NoFxAiOS/nofx) | AGPL-3.0 | Excluded: a self-hosted trading terminal with an Autopilot mode, against invariants 4 and 5. |
| [TraderAlice/OpenAlice](https://github.com/TraderAlice/OpenAlice) | AGPL-3.0 | Excluded: an order-execution workspace; its approve-before-send flow is worth knowing about, but JARVIS never sends orders. |

Submodules are pinned and shallow, live outside `jarvis/` and `tests/`
(pytest collects only `tests/`), and nothing in them is imported or run.
Fetch them on a fresh clone with `git submodule update --init --depth 1`.
