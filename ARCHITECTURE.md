# ARCHITECTURE.md

## Layers

```
┌───────────────────────────────────────────────────────────────────┐
│ RESEARCH            offline, historical, reproducible             │
│   history · features · backtest · walk-forward · Monte Carlo      │
│   stress tests · research ledger · strategy admission             │
└───────────────────────────────────────────────────────────────────┘
                    │ produces validated, frozen StrategyDefinition
                    ▼
┌───────────────────────────────────────────────────────────────────┐
│ LIVE INTELLIGENCE   online, current, provenance-stamped           │
│   quotes · portfolio · regime · news/events · catalysts · macro   │
└───────────────────────────────────────────────────────────────────┘
                    │ RegimeState, PortfolioState, Quote, MarketEvent
                    ▼
┌───────────────────────────────────────────────────────────────────┐
│ DECISION ENGINE     deterministic Python only                     │
│   strategy logic -> TradeSignal -> sizing -> TradeProposal        │
└───────────────────────────────────────────────────────────────────┘
                    │ TradeProposal + GateLedger
                    ▼
┌───────────────────────────────────────────────────────────────────┐
│ EXECUTION ENGINE    the ONLY component that may place an order    │
│   reconcile · review · risk · submit · confirm · journal          │
└───────────────────────────────────────────────────────────────────┘
```

`RiskManager` sits across the Decision/Execution boundary with veto authority.
Circuit breakers can halt any of it at any time without permission.

## Where the LLM is, and is not

**Permitted:** news classification, event extraction, catalyst interpretation,
company research, hypothesis generation, exposure mapping, thesis summaries.

**Forbidden:** producing an order, sizing a position, overriding a risk check,
promoting a strategy, changing a limit.

The seam is `MarketEvent`. A language model may populate its descriptive fields.
Deterministic Python decides what, if anything, that implies for capital.

## Data flow contract

Every datum crossing a layer boundary carries `Provenance`: provider, data type,
symbol, `event_time`, `publication_time`, `retrieval_time`, market session,
delayed flag, cache-hit flag, and quality flags.

Two timestamps matter and are kept separate:

- `event_time` — when the fact became true. Freshness is measured from this.
- `publication_time` — when it became knowable. Point-in-time correctness in
  backtests is judged against this.

Conflating them is the mechanism by which a backtest reads tomorrow's news.

## Key modules

| Module | Responsibility |
|---|---|
| `core/clock.py` | Sessions, NYSE holidays, early closes, DST-safe conversion |
| `core/provenance.py` | Provenance, freshness policies, `StaleDataError` |
| `core/market.py` | Quote, Bar, PriceBook, Tradability; spread and depth logic |
| `core/portfolio.py` | Position, PortfolioState, exposure, deployable capital |
| `core/orders.py` | OrderIntent (self-validating), BrokerOrder, Execution |
| `core/pipeline.py` | PipelineStage, GateLedger — pipeline enforcement |
| `core/signals.py` | TradeSignal, ExitPlan (ratchet-only), RiskDecision, TradeProposal |
| `core/events.py` | MarketEvent, dedup, verification levels |
| `core/regime.py` | RegimeState, exposure multiplier (≤ 1.0 always) |
| `core/strategy.py` | StrategyDefinition, lifecycle graph, promotion criteria |
| `providers/` | Protocols, quota budgeting, health, six HTTP clients |
| `risk/` | Policy loading and guarding, breakers, RiskManager |

## Storage plan

| Store | Use |
|---|---|
| SQLite (WAL) | operational state, orders, journal, audit log |
| DuckDB | research analytics over Parquet |
| Parquet | normalised historical bars, features, events |

Point-in-time data is never silently overwritten. Large datasets never enter git.

## Concurrency and failure

- Async I/O for providers, serialised per provider by `RequestBudget`.
- Retries with exponential backoff on transport errors only; 4xx is not retried.
- Every provider failure degrades to a health status and a freshness gate, never
  to a silent default.
- Risk state is persisted atomically (temp file + replace) so a crash mid-write
  cannot corrupt a halt.
