# DATA_CATALOG.md

What each provider actually gives us. **Only capabilities confirmed by a real
successful request are marked VERIFIED.** Nothing is assumed from marketing
pages or plan descriptions.

Last verified: **2026-09-02**, by `scripts/validate_providers.py` against live
credentials.

---

## Status summary

| Provider | Credential | Status | Role |
|---|---|---|---|
| Robinhood | MCP/OAuth (Claude session) | **VERIFIED read-only** | Broker, account truth, execution quote |
| Tiingo (free tier) | `TIINGO_API_TOKEN` | **VERIFIED while it was the paid plan** (history, news, fundamentals); free tier connected 2026-12-10, limits UNVERIFIED | Extra history and news. The operator cancelled the paid Power plan. |
| EODHD | `EODHD_API_KEY` | **VERIFIED 2026-12-09 — daily history, splits, dividends, delisted list** | Survivorship-complete history (paid) |
| FRED | `FRED_API_KEY` | **VERIFIED — incl. ALFRED vintages** | Macro / regime |
| Finnhub | `FINNHUB_API_KEY` | **VERIFIED — more entitled than expected** | Secondary news, corroboration |
| Marketaux | `MARKETAUX_API_TOKEN` | **VERIFIED** | Supplemental global news |
| SEC EDGAR | `SEC_USER_AGENT` | **VERIFIED** | Primary filings |
| GDELT | none | **VERIFIED** (slow, flaky) | Geopolitical radar |
| Alpha Vantage | `ALPHAVANTAGE_API_KEY` | IN USE (enabled in the web app 2026-12-10; not covered by `validate_providers.py`) | News sentiment, earnings estimates, cross-check; free 25/day |
| FMP, Twelve Data, Massive, Alpaca | per-provider keys | IN USE (enabled in the web app 2026-12-10; budgets in `free_stack.py`) | Bar fallbacks, movers, statements, news |
| yfinance | none | IN USE on the Mac; unofficial scrape, no SLA | The Mac tools' default; extra cross-check, never sole source |

---

## Tiingo Power — VERIFIED

**Base URL is the host root: `https://api.tiingo.com`.**
Auth: `Authorization: Token <token>` header.

> ⚠️ `/api/test/` is a probe path, **not** the data root. Basing the client on
> `https://api.tiingo.com/api` makes the health check return 200 while every
> data endpoint 404s. This actually happened; see D-012. The Tiingo health check
> now pulls a real daily record, and `tests/unit/test_provider_urls.py` pins the
> URLs.

| Capability | Path | Verified result |
|---|---|---|
| Daily EOD prices | `/tiingo/daily/{t}/prices` | ✅ SPY back to **1995-01-03** |
| Metadata | `/tiingo/daily/{t}` | ✅ name, exchange, `startDate`, `endDate` |
| News | `/tiingo/news` | ✅ articles with ids, timestamps, tickers |
| **Fundamentals** | `/tiingo/fundamentals/{t}/statements` | ✅ **entitled** — quarterly cash flow / income / balance sheet by `dataCode` |

### Corporate actions — VERIFIED correct

AAPL 2020-08-25 returns `close=499.30`, `adjClose=120.98`, plus `adjOpen`,
`adjHigh`, `adjLow`, `adjVolume`, `divCash`, `splitFactor`. The 4:1 August 2020
split is correctly reflected in the adjusted series. **Backtests must use the
`adj*` fields**; raw `close` is unadjusted and will manufacture fake gaps.

### Survivorship bias — the important finding

**Tiingo retains delisted securities.** Verified:

| Ticker | Event | `endDate` | History |
|---|---|---|---|
| `TWTR` | taken private Oct 2022 | 2022-10-28 | ✅ retrievable |
| `ATVI` | acquired by Microsoft Oct 2023 | 2023-10-13 | ✅ retrievable |

**But bankruptcies are renamed, and this is a trap:**

| Live ticker | Result | Bankruptcy ticker | Result |
|---|---|---|---|
| `SIVB` | **404** | `SIVBQ` | ✅ history from 1990-03-26 |
| `FRC` | **404** | `FRCB` | ✅ history from 2010-12-09 |

A failed company gets a `Q` suffix, so the ticker a strategy knew it by no
longer resolves. Worse, `SIVBQ` and `FRCB` report `endDate=2026-09-01` — they
still quote as bankrupt shells, so **`endDate` is not a reliable delisting
marker**.

Older failures are worse still: `LEHMQ` (Lehman) and `ENRNQ` (Enron) return
metadata with `startDate=None, endDate=None` — **the ticker exists but has no
price history at all.**

**Conclusion.** Survivorship bias is *addressable but not free*. A point-in-time
universe cannot be reconstructed from today's ticker list, because dead tickers
either 404 or silently changed symbol. Doing this properly needs a historical
ticker-change / constituent map, which JARVIS does not yet have. Until it does,
every cross-sectional backtest must state which universe-construction method it
used and treat its results as optimistic by an unquantified amount.

This is now the top open research risk, tracked in `docs/FUTURE_DATA_GAPS.md`.

---

## EODHD (EOD Historical plan) — VERIFIED 2026-12-09

Client: `jarvis/providers/market/eodhd.py` (`EodhdClient`). Also the first bar
source in `free_stack.daily_bars` when the key is set, and selectable in
`scripts/backfill_bars.py --source eodhd`. Plan limits: 100,000 calls/day,
1,000/minute; budgeted at 90,000 and 900.

| Capability | Path | Verified result |
|---|---|---|
| Daily EOD | `/api/eod/{T}.US` | ✅ AAPL 2014→today, 3,254 bars into `BarRepository` |
| Splits | `/api/splits/{T}.US` | ✅ AAPL 7:1 (2014-06-09), 4:1 (2020-08-31) placed on the ex-date bar |
| Dividends | `/api/div/{T}.US` | ✅ `unadjustedValue` used as `div_cash` |
| Listings | `/api/exchange-symbol-list/US[?delisted=1]` | ✅ ~50k live, ~60k delisted |
| Delisted history | `/api/eod/{T}_old.US` | ✅ reused tickers carry an `_old`/`_oldN` suffix |

**Field conventions (the trap):** `open/high/low/close` are RAW, but `volume`
is split-ADJUSTED. AAPL 2020-08-28: close 499.23, volume 187,629,916 = 4 × the
46,907,479 shares that traded. The client divides volume by every later split
so the store holds raw shares and raw dollar volume stays honest.

**Adjustment cross-check:** the store's derived total-return series matches
EODHD's own `adjusted_close` on 3,254/3,254 AAPL rows and 4,260/4,260 SPY rows
(none beyond 0.5%).

**Survivorship coverage, measured:** of the 755 insider-buying events (out of a
2,000-event sample) that the free feeds could not price, EODHD priced 668
unambiguously and 7 more ambiguously (sample 62% → 96%). 25 of the remaining
events delisted within 90 sessions of the filing; a study that requires 90
forward bars drops exactly those, which is itself a survivorship bias.

**Reused tickers are not always `_old`:** `RDUS` returns both Radius Health
(`RDUS_old`) and Radius Recycling, whose earlier history EODHD files under the
new ticker. `pick_listing` reports such dates as ambiguous rather than guess.

---

## FRED / ALFRED — VERIFIED

Base `https://api.stlouisfed.org/fred`, `?api_key=`, `file_type=json`.
Documented limit 120 req/min. Missing observations encode as `"."`, handled.

- Observations: ✅ DGS10 returned 21 points for August 2026 (last 4.75).
- **ALFRED point-in-time vintages: ✅ VERIFIED and materially different.**

Real GDP for 2020-Q1:

| Source | Value |
|---|---|
| As known on 2020-09-01 (vintage) | **19,010.848** |
| As revised today | **20,709.212** |

A **9% difference** on the same quarter. Any backtest that reads today's macro
series is reading numbers nobody had at the time, and every macro-conditioned
strategy will look better than it was. `FredClient.get_observations(vintage=...)`
is therefore **mandatory** in research and optional only for a live regime read.

Planned series: DGS10, DGS2, T10Y2Y, FEDFUNDS, CPIAUCSL, UNRATE, VIXCLS,
DTWEXBGS, DCOILWTICO, BAMLH0A0HYM2, NFCI.

---

## Finnhub — VERIFIED, broader entitlement than assumed

Base `https://finnhub.io/api/v1`, `X-Finnhub-Token` header, ~60 calls/min free.

| Endpoint | Verified |
|---|---|
| `/quote` | ✅ |
| `/company-news` | ✅ 114 articles for AAPL over 5 days |
| `/news` (general) | ✅ 100 articles |
| `/stock/recommendation` | ✅ entitled |
| `/stock/profile2` | ✅ entitled |
| `/stock/metric?metric=all` | ✅ entitled |

Recommendation trends and basic financials being available is more than the free
tier was assumed to give. Useful as **corroboration and context only** — analyst
consensus is never treated as truth, and news sentiment alone is never alpha.

---

## Marketaux — VERIFIED

Base `https://api.marketaux.com/v1`, `?api_token=`.

- ✅ Entity-filtered news returns articles with an `entities` array (9 entities
  on the sample), which is its real differentiator over the other feeds.
- Corpus size reported as ~5.39M articles.
- **Quota is the binding constraint** (~100/day, still flagged as an estimate).
  Two calls consumed during validation.

Spend it on scheduled sweeps, finalist research, and verification of important
events. **Never polling.**

---

## SEC EDGAR — VERIFIED

Base `https://data.sec.gov`. No key; a contactable `User-Agent` is required and
requests without one are refused. CIKs must be **zero-padded to 10 digits**.

| Resource | Verified |
|---|---|
| `/submissions/CIK##########.json` | ✅ Apple Inc., recent forms include 4, 3, 8-K/A, 144, 10-Q, 8-K |
| `/api/xbrl/companyfacts/CIK##########.json` | ✅ taxonomies `dei` + `us-gaap`, **503 us-gaap concepts** |

503 XBRL concepts per company is a genuinely rich fundamental dataset, free,
point-in-time by construction (each fact carries its filing date). This is the
strongest fundamental source in the stack and outranks secondary news for any
company-specific claim.

Filings of interest: 10-K, 10-Q, 8-K, Form 4, 13D/G, 13F.

---

## GDELT — VERIFIED, slow and flaky

Base `https://api.gdeltproject.org/api/v2`, no credential.

Measured: **20–45 seconds** per request, and intermittent outright connection
refusals (failed once mid-validation, succeeded on retry). Configured with a 90s
timeout and 3 retries; never on the execution path.

Role: **event radar**. It detects that something may be happening. It never
establishes that something did happen and never produces a trade alone.

---

## Alternative data — deliberately absent

`AlternativeDataProvider` exists as an interface, implemented by nothing. JARVIS
has **no** congressional-trade, lobbying, dark-pool, government-contract, or
hedge-fund-aggregation data and must not pretend otherwise.

Free institutional context via SEC only, with strict semantics: **13F** is
delayed quarterly holdings, never "Wall Street is buying today"; **Form 4** must
separate open-market purchases from grants and option exercises; **13D/G** track
meaningful ownership changes.

---

## Current monthly data cost

**EODHD (EOD Historical) only.** Tiingo's paid Power plan was cancelled; its free tier is still used. Everything else in the stack is free at the
tier in use — and Finnhub and SEC both turned out to provide more than assumed,
which weakens rather than strengthens any case for buying more data.
