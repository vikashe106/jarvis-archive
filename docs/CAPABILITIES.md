# Capabilities: every account, adapter and data feed JARVIS touches

Plan P2 #14 (2026-09-25). One dated record per venue, so a design decision
never rests on a broker's marketing page or a remembered fact.

Labels, as in docs/ROBINHOOD_CAPABILITIES.md:
- **VERIFIED (date)**: seen in a real response or an observed run on that date.
- **DOCUMENTED**: from a schema, SDK or vendor docs; not exercised here.
- **REPORTED**: a claim from outside (e.g. the 2026-09-24 external review)
  not checked here. Never build on it without verifying.

Re-verify a row when its venue's code changes, and at least quarterly.

## Brokerage

> **The Webull sections below are RETIRED (operator, 2026-12-10)**: kept as a record
> of what was verified while it ran. Robinhood is the only real-money broker. The registered paper experiment uses two Alpaca paper
> accounts (`docs/PAPER_TIMING_EXPERIMENT.md`).

### Webull sandbox, INDIVIDUAL_CASH (APEX paper book)
| Capability | Status |
|---|---|
| Host api.sandbox.webull.com; keys see 5 sandbox accounts (events cash, individual margin, futures, individual cash, crypto) | VERIFIED 2026-09-24 |
| $1,000,000 simulated; trades not visible in the Webull app | VERIFIED 2026-09-23 |
| LIMIT, DAY, CORE session, whole shares (the adapter refuses anything else) | VERIFIED 2026-09-23 (adapter `order_payload`) |
| Fills are simulated and near-instant (WB 7,323 sh filled 0.5 s after placement at the limit) -- NOT evidence of real execution quality | VERIFIED 2026-09-24 |
| Order detail by our client order id (`get_order_detail`); unknown id -> "Order not present" | VERIFIED 2026-09-24 |
| CAT fee $0.02 recorded on a fill | VERIFIED 2026-09-24 |
| Broker-side stop orders | NOT USED: JARVIS stops are soft, checked every 15 min (docs/PAPER_TRADING.md) |
| Order history page_size must be 10-100 | VERIFIED 2026-09-24 |

### Webull sandbox, INDIVIDUAL_MARGIN (AI & semis comparison book)
Same as above, plus: buying power $4,000,000 (4x) -- **never used**: the
runner sizes from account value and the RiskManager's cash check. VERIFIED 2026-09-24.

### Robinhood ••••0002 "Agentic" (the only account a strategy may ever trade)
Full record: docs/ROBINHOOD_CAPABILITIES.md (VERIFIED 2026-09-01). Key rows:
| Capability | Status |
|---|---|
| Account type limited_margin; the only agentic-tradable account of three | VERIFIED 2026-09-01 |
| Long only; no short selling | VERIFIED 2026-09-01 |
| Fractional shares need a market order, so a fractional position cannot carry a broker-side stop -> whole shares | VERIFIED 2026-09-01 |
| Stops are regular-hours only; no trailing-stop primitive | VERIFIED 2026-09-01 |
| Options level 2 available; the operator does not trade options | VERIFIED 2026-09-02 |
| Portfolio reports crypto_value separately from equities (JARVIS counts it since 2026-09-24) | VERIFIED 2026-09-24 |
| Small account: whole-share feasibility makes most >$100 stocks unbuildable at normal weights | VERIFIED 2026-09-25 (feasibility module) |
| JARVIS reads it through a read-only client; the chat's 8 order/cancel/exercise tools are removed | VERIFIED 2026-09-25 (tests/unit/test_chat_guardrails.py) |
| Stop execution can differ materially from the stop price (gaps) | REPORTED (Robinhood's own disclosures, via the external review) |


## Regulation
| Claim | Status |
|---|---|
| FINRA's replacement of the pattern-day-trader rule took effect 2026-06-04, with a broker transition period through 2027-10-20 | REPORTED (external review; memory note says "PDT eliminated June 4, 2026") -- not verified against FINRA or Robinhood's implementation |
| Cash-account settlement is T+1 | REPORTED (Investor.gov via the external review); ••••0002 is limited margin, so good-faith-violation rules may not bind the same way |
| JARVIS is a 2-20 day swing system, so day-trade limits are not a binding design constraint either way | design (CLAUDE.md) |

## Market data
| Source | What | Status |
|---|---|---|
| Webull market data | Live quotes used for every decision (15 s freshness budget) | VERIFIED daily in runner logs |
| Webull daily bars | Nightly append to the bar store (refresh_bars_webull.py); regime ETFs included since 2026-09-24 | VERIFIED 2026-09-24 |
| Tiingo | Historical daily bars in the store (31k symbols incl. delisted); being cancelled, so new symbols get no raw history | VERIFIED 2026-09 (see refresh_bars_webull.py docstring) |
| Alpaca free | Historical SIP 1-minute bars and NBBO quotes back to 2016 | VERIFIED 2026-09-23 |
| Alpaca free | LIVE feed is IEX-only; free SIP needs delayed queries, so it cannot satisfy a 15 s budget | REPORTED (Alpaca docs via external review); not used live |
| Alpaca/Benzinga news | Headlines back to 2016 | VERIFIED 2026-09-24 |
| SEC insider datasets | Quarterly, published with a lag (2026Q3 absent on 2026-09-24) | VERIFIED 2026-09-24 |
| FRED | Macro series (10 on the dashboard) | VERIFIED 2026-09-23 |
| Massive/Polygon, FMP, Alpha Vantage, Twelve Data, Finnhub | Free tiers with per-provider budgets (jarvis/providers/free_stack.py); budgets are per process, not shared across processes | VERIFIED 2026-09-23 (keys work); cross-process budget: known gap |

## Known gaps (not yet fixed)
- Provider budgets are enforced per process; two processes can each spend the
  full budget. Centralising them needs a shared counter (e.g. a small file
  lock or sqlite), not done.
- No real-fill cost data: sandbox fills are simulated (E6 needs the operator's
  real Robinhood fills, read-only).
