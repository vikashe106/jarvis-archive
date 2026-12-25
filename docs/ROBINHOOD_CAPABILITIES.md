# Robinhood Agentic Trading (MCP) — Verified Capabilities

**Verified:** 2026-09-01, by live calls against the `robinhood-trading` MCP
server exposed in the Claude session.
**Method:** read-only tools were called against the real account. No write tool
(`place_equity_order`, `cancel_equity_order`, `review_equity_order`) was called.

> **Tool names (audit 2026-12-13).** The claude.ai connector's tool list, observed this session,
> has `place_advanced_order` and `cancel_advanced_order` and none of the `place_equity_order` /
> `place_option_order` / `place_crypto_order` names used below. Everything below was verified
> 2026-09-01 to 09-03 and is NOT re-verified. The order-tool guard lists were extended to the
> advanced-order names on 2026-12-13.

Everything marked **VERIFIED** was observed in an actual response. Everything
marked **DOCUMENTED** comes from the tool schema or an MCP resource but has not
been exercised. Nothing here is assumed.

---

## 1. Access model — the single most important constraint

The login has more than one brokerage account. **Only one is agentic-tradable.**

| Account | Type | Nickname | Agentic | JARVIS access |
|---|---|---|---|---|
| ••••0001 | margin | (default) | **false** | read-only |
| ••••0002 | limited_margin | **Agentic** | **true** | **read + write** |

- `get_accounts` returns `agentic_allowed` per account. **VERIFIED.**
- Write tools reject non-agentic accounts outright. **DOCUMENTED.**
- `ROBINHOOD_ACCOUNT_NUMBER` in `.env` must be the agentic account. JARVIS must
  refuse to trade any other account even if asked.

### Live state at discovery

[Balances, positions and resting orders removed from the public copy.]

> This is real money with pre-existing agentic orders. JARVIS must **reconcile
> with** this state on startup, never assume it owns a clean account, and never
> cancel an order it did not place without an explicit operator instruction.

---

## 2. What JARVIS **cannot** do — hard constraints

From the `trading://feature-availability` MCP resource. **VERIFIED (resource).**

| Capability | Status | Consequence for JARVIS |
|---|---|---|
| **Short selling** | app-only; needs a *non-agentic* margin account | **Long-only.** The hedge engine cannot short. Hedging must use inverse/defensive ETFs and cash reduction. |
| **Options** | **AVAILABLE — VERIFIED live 2026-09-02** | See section 2a. The original app-only note was wrong. |
| **Crypto trading** | app-only | Excluded. (Crypto *quotes/positions* are readable.) |
| **Futures / event contracts** | app-only | Excluded. |
| **Fractional or notional orders in extended hours** | app-only | Fractional is regular-hours only, always. |

---

## 2a. Options: AVAILABLE. The original conclusion was wrong.

**VERIFIED live 2026-09-02 via `review_option_order`.**

The first capability sweep recorded options as app-only and excluded them from
v1. That was incorrect. A read-only review of a single-leg long call on the
agentic account returned **`"order_checks": {}`** -- no blocking checks -- along
with a full quote, Greeks, fee breakdown and collateral. Nothing was placed.

Confirmed facts:

- Agentic account ••••0002 reports `option_level: option_level_2`.
- `review_option_order` accepts **1 to 4 legs** with `ratio_quantity`, so
  verticals, condors, calendars and rolls are all expressible.
- Order types: `limit`, `market`, `stop_limit`, `stop_market`. **Only `limit` is
  available with 2 or more legs.**
- `time_in_force`: `gfd` or `gtc`. Market orders must be `gfd`.
- `market_hours` supports `regular_hours`, `regular_curb_hours` and
  `regular_curb_overnight_hours`.

### Costs: the fee is trivial, the spread is not

Measured on the reviewed contract (F, $1 strike, 2026-09-18 expiry):

| Item | Value |
|---|---|
| Total fee per contract | **$0.04** (OCC $0.02 + OR $0.02) |
| Bid / ask | 12.75 / 13.00 |
| Mark | 12.875 |
| Implied round-trip spread cost | **~1.9% of mark** |

The commission is negligible and the spread is roughly forty times larger. Any
options cost model must be driven by the spread, not the fee. The API also
returns `high_fill_rate_buy_price` and `low_fill_rate_buy_price`, which are the
broker's own realistic-fill estimates and are more honest inputs to a cost model
than the mid.

### What this does NOT yet mean

`RiskManager` models none of this. Assignment risk, short-leg collateral,
expiry, pin risk and the fact that an option is a decaying instrument are all
absent from the current risk envelope. Enabling options is a **risk-policy
change requiring operator edits to `risk_policy.yaml`**, not a feature toggle,
and the deterministic risk layer has to learn options before any option order
may pass the pipeline.

**UPDATE 2026-09-03.** `jarvis/risk/options.py` now supplies that envelope. It
models maximum loss by evaluating the expiry payoff (general across all 1-4 leg
combinations, rather than pattern-matching named structures), collateral secured
at the strike rather than the premium, the expiry-versus-holding-period
contradiction, pin risk on a short leg near its strike, and the ~1.9% spread as
the real cost. Unbounded structures return None and are refused: net short calls
above the highest strike, and any calendar, whose near-expiry value depends on
implied volatility rather than on contract arithmetic.

Two things did **not** change.

`allow_options` is still false, and turning it on is still an operator edit.

And an option order still cannot pass the pipeline, now for a different and more
specific reason: `TradeSignal` carries no strike, expiry or right, so
`OptionRiskModel` has nothing to read from a signal. `RiskManager` therefore
refuses OCC-format symbols on the equity path *even when the flag is on* --
enabling it before the signal is extended would apply the equity envelope to an
option, where one contract controls a hundred shares. Extending `TradeSignal` is
the remaining work.

Worth recording: `allow_options: false` had sat in the policy since the first
commit and **nothing read it**. The flag gave assurance and enforced nothing,
which is the same gap `max_sector_pct` had. Both are now closed.

---

## 3. Order capabilities

### Order types — **VERIFIED via schema; stop orders VERIFIED live**

`market`, `limit`, `stop_market`, `stop_limit`.

**There is no trailing-stop order type.** A trailing stop must be synthesised by
JARVIS as cancel-and-replace of a `stop_market` order, and may only ever ratchet
in the protective direction (`ExitPlan.tighten_to` enforces this).

### Session rules — **DOCUMENTED, encoded in `SESSION_ORDER_TYPES`**

| Session | Clock (ET) | Accepted order types |
|---|---|---|
| Pre-market | 07:00–09:30 | limit only |
| Regular | 09:30–16:00 | market, limit, stop_market, stop_limit |
| After-hours | 16:00–20:00 | limit only |
| Overnight (24 Hour Market) | 20:00–07:00 | limit only |

Two consequences that shape strategy design:

1. **Protective stops do not exist outside regular hours.** A `stop_market`
   order tagged `regular_hours` and placed after the close silently queues to
   the next open. Overnight gap risk is therefore **structurally unhedgeable**
   at this broker. Position sizing must assume the stop is not live overnight.
2. A market order placed after hours does not execute — it queues. For an
   immediate fill outside regular hours the only instrument is a marketable
   limit tagged to that session.

### Fractional shares — **VERIFIED (positions are fractional)**

- Fractional requires `type=market` **and** `market_hours=regular_hours`.
- Up to 6 decimal places. No fractional short sells.
- **Therefore a fractional position cannot carry a broker-side protective
  stop**, because a stop order is not a market order. `risk_policy.yaml` sets
  `require_whole_shares_when_stop_required: true` and the RiskManager rounds
  down to whole shares whenever a stop is required.

### Idempotency — **DOCUMENTED**

`place_equity_order` accepts `ref_id` (UUID). Re-send the *same* `ref_id` on a
transport retry; the upstream deduplicates. `OrderIntent.client_ref_id` carries
it. The gateway also returns `DUPLICATE_ORDER` for the same order inside a dedup
window.

### Tax lots — **DOCUMENTED**

`tax_lots` allows specified-lot selling (`get_equity_tax_lots` → `open_lot_id` +
quantity, ≤30 lots, US only). Not allowed with `dollar_amount`, stop orders,
`all_day_hours`, or fractional limit orders. Useful later for tax-aware exits.

### Review before placement — **DOCUMENTED**

`review_equity_order` simulates and returns the current quote plus pre-trade
alerts (buying power, PDT, instrument halt). This is the `BROKER_REVIEW` /
`REVIEW_WARNINGS` stage of the pipeline and must not be skipped.

---

## 4. Read capabilities — verified

| Tool | Verified | Notes |
|---|---|---|
| `get_accounts` | **VERIFIED** | `agentic_allowed` is the authorisation flag. Does *not* return reliable buying power. |
| `get_portfolio` | **VERIFIED** | Authoritative buying power, cash, per-asset-class value. |
| `get_equity_positions` | **VERIFIED** | `shares_available_for_sells` vs `quantity` — sizing an exit off the wrong one gets rejected. `intraday_quantity` supports PDT reasoning. |
| `get_equity_quotes` | **VERIFIED** | Regular *and* extended last-trade prices with separate timestamps, bid/ask, official prior close. |
| `get_equity_orders` | **VERIFIED** | Filter by `state`, `symbol`, `placed_agent`. `placed_agent="agentic"` identifies JARVIS's own orders. |
| `get_equity_tradability` | **VERIFIED** | Per-session eligibility, fractional flags, short-selling flag, account-type tradability. Max 10 symbols. |
| `get_equity_historicals` | DOCUMENTED | OHLCV; `adjustment_type` defaults to `split` (correct for backtesting); `interpolated` flag marks synthesised bars. Max 10 symbols. |
| `get_equity_price_book` | DOCUMENTED | Level 2 depth. Max 4 symbols. |
| `get_equity_fundamentals` | DOCUMENTED | Valuation, market cap, 52-week range, trailing volume averages. Max 10. |
| `get_financials`, `get_earnings_calendar`, `get_earnings_results` | DOCUMENTED | Company financials and earnings. |
| `get_equity_tax_lots` | DOCUMENTED | Open lots for specified-lot selling. |
| `get_realized_pnl`, `get_pnl_trade_history` | DOCUMENTED | Bucketed realised P&L; aggregate only, not per-trade. |
| `run_scan` / `create_scan` / `get_scanner_filter_specs` | DOCUMENTED | Server-side screening. |
| `get_sec_filing*` | DOCUMENTED | SEC filings via the broker; JARVIS prefers EDGAR directly as primary source. |
| `get_equity_news` | DOCUMENTED | Broker-sourced news; treated as one more provider, not as truth. |

### Verified quote shape

`get_equity_quotes` returns `last_trade_price` (regular) **and**
`last_non_reg_trade_price` (extended) with independent timestamps. The current
price is whichever timestamp is newer — and the MCP guide itself warns to check
that the timestamp is recent before calling it current. This is exactly the
freshness rule in `jarvis/core/provenance.py`.

Observed after-hours spread on S (SentinelOne): bid 20.43 / ask 20.76 = **160
bps**, versus SPY at ~1 bp. Confirms that extended-hours spread gating is not
theoretical.

---

## 5. Pattern Day Trader — unresolved, handled conservatively

The agentic account is `limited_margin` with ~$1.5k equity. A margin account
under $25,000 is normally limited to **3 day trades per rolling 5 business
days**, and `review_equity_order` lists PDT among its pre-trade alerts.

**Not yet verified** how Robinhood applies PDT to this specific account type.
Until verified, `risk_policy.yaml` enforces the conservative limit
(`max_day_trades_per_5_business_days: 3`).

**This is the binding constraint on intraday strategy research.** Horizons of
5–60 minutes are largely unusable at this account size — a strategy generating
several signals a day cannot be traded. Multi-day horizons avoid the rule
entirely. Research priority should follow that reality.

---

## 6. Error taxonomy — `trading://api-errors`

| Code | Meaning | JARVIS response |
|---|---|---|
| `RATE_LIMIT_EXCEEDED` | too many requests | back off; tighten local budget |
| `SERVICE_DISABLED` | broker-side kill switch | trip circuit breaker; stop new risk |
| `DUPLICATE_ORDER` | same order within dedup window | treat as success-or-unknown; reconcile before retrying |
| `NOT_FOUND` | resource missing | reconcile |
| `UNAUTHENTICATED` | no valid token | AUTH_REQUIRED; halt trading |
| `INVALID_REQUEST` | missing params | bug; fail loudly |

Rate limits are **not published**. `DEFAULT_BUDGETS` uses a conservative
estimate flagged `is_estimate=True`, corrected from observed 429s.

---

## 7. Authentication

Robinhood authenticates through the **Claude MCP session / OAuth**, not through
credentials in `.env`. There is no Robinhood password, MFA secret, or token in
JARVIS configuration, and there must never be.

**Architectural consequence:** the Python process cannot reach Robinhood on its
own — the MCP tools live in the Claude session. `jarvis health` therefore
reports the broker as `MISSING`/`NOT_CHECKED` with an explicit note rather than
inventing a status. Bridging the Python execution engine to the broker is an
open design question for Phase 2; see `DECISIONS.md` D-007.

---

## 8. Safety implications, summarised

1. Only ••••0002 is writable. Everything else is read-only.
2. Long-only equities. No shorting, no crypto, no futures. **Options ARE
   available and verified** (section 2a), but RiskManager does not model
   them, so no option order may pass the pipeline until it does.
3. Fractional positions cannot hold protective stops → round to whole shares.
4. Stops are regular-hours only → overnight gap risk is unhedged.
5. Pre-existing agentic orders exist → always reconcile, never clobber.
6. PDT probably caps day trades at 3 per 5 business days → favour multi-day.
7. No trailing-stop primitive → synthesise, ratchet-only.
8. `ref_id` idempotency is mandatory on every submission.
