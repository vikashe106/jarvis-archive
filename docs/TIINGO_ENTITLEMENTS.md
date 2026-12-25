# Tiingo entitlements — what the $30/month actually buys

> **HISTORICAL (audit 2026-12-13).** This audited the paid Power plan, which the operator cancelled
> (2026-12-10). What the free tier is entitled to, and its limits, are UNVERIFIED. Do not rely on the
> "entitled" rows below for the current account.

**Audited live 2026-09-02 against the configured token.** Every row below was
called and its response inspected; this is not from documentation.

## Entitled and working

| Endpoint | Returns | Using it? |
|---|---|---|
| `/tiingo/daily/<t>/prices` | **`adjOpen`, `adjHigh`, `adjLow`, `adjClose`, `adjVolume`** plus raw OHLCV, `divCash`, `splitFactor` | Partly — see below |
| `/tiingo/daily/<t>` | ticker metadata, `startDate`, `endDate`, `exchangeCode` | Yes |
| `/tiingo/news` | id, publishedDate, title, url, description, source, tags, tickers | Barely |
| `/tiingo/fundamentals/<t>/daily` | real values, but **only ~4 sample tickers** — see correction | No |
| `/tiingo/fundamentals/<t>/statements` | real values, same sample-ticker limit | No |
| `/tiingo/fundamentals/definitions` | 85 data codes with units and statement type | **No** |
| `/tiingo/fundamentals/meta` | 20,264 tickers, but `sector` and `industry` are **NOT entitled** — see correction | n/a |
| `/iex/<t>/prices` | intraday bars, `resampleFreq` from 1min upward | **No** |
| `/iex/<t>` | top-of-book: bid, ask, mid, last, timestamps | **No** |
| `/tiingo/crypto/prices` | crypto OHLCV | Not applicable (broker cannot trade crypto) |
| `/tiingo/fx/<pair>/prices` | FX OHLCV | Not applicable |

## Not entitled

| Endpoint | Status |
|---|---|
| `/tiingo/corporate-actions/<t>/distributions` | HTTP 403 |
| `/tiingo/corporate-actions/<t>/splits` | HTTP 403 |

Split and dividend information still arrives inside the daily price response as
`splitFactor` and `divCash`, so nothing is actually lost.

## The three that matter, in order

**1. `adjOpen` / `adjHigh` / `adjLow` already exist and we do not store them.**
The bar cache keeps only raw OHLCV and derives `adj_close` locally, which is why
this project has now shipped the same split-adjustment bug twice. Tiingo does the
adjustment correctly and hands it over. Storing their adjusted columns removes a
whole class of bug rather than guarding against it.

**2. CORRECTED — sector data is NOT entitled on this plan.**
The `meta` endpoint returns 20,264 rows and the `sector`, `industry` and
`sicCode` *fields* are present, but their *values* are the literal string
`"Field not available for free/evaluation"`. Measured across the 4,807
cached symbols: 3,621 UNKNOWN, 1,178 placeholder, 8 real.

This was first recorded here as a win because the audit inspected field
*names* and not field *values*. Checking that a key exists is not checking
that data exists.

`max_sector_pct: 0.35` therefore stays unenforceable via Tiingo. The free
route is SEC EDGAR's `submissions` endpoint, which carries `sic` and
`sicDescription` per filer and pairs with the CIK map already cached.

**3. CORRECTED AGAIN — fundamentals cover about four sample tickers.**
AAPL, MSFT, JPM and WMT return real data. AMZN, NVDA, GOOGL, XOM, BKNG,
SPY, QQQ and every mid-cap tried return **HTTP 400**. Three of twenty
tickers had coverage; across the first 60 symbols in the bar cache, one did.

The values that do come back are genuine — AAPL `marketCap`
4,572,173,922,800 on 2026-08-20, Q3 `freeCashFlow` 31,914,000,000 — but the
history only reaches 2023-09-05, about three years.

**The method error is worth recording.** The audit spot-checked AAPL, which
is in every data provider's free sample, and generalised from it. A single
famous ticker cannot distinguish an entitlement from a demo. Probe a random
mid-cap instead.

So there is no Tiingo route to a size control. The free and better route is
**SEC shares outstanding times price**: `dei:EntityCommonStockSharesOutstanding`
carries a filing date, so a market cap built from it is point-in-time by
construction rather than by trust, and it covers the whole SEC universe
rather than four names.

## Consequences already recorded

- The bar schema should carry Tiingo's adjusted columns. Until it does,
  `apply_close_factor` in `jarvis/storage/bars.py` is the only sanctioned way to
  use open and close together.
- IEX intraday history is shallow: roughly 6 months at 5-minute and 13 months
  hourly, measured 2026-09-02. It is also IEX-only, a fraction of consolidated
  volume, so intraday prices are not the full market.
