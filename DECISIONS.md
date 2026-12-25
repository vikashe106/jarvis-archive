# DECISIONS.md

Architecture decision record. Append; do not rewrite history.

---

### D-001 — Decimal, not float, for all money and quantities
**2026-09-01 · Accepted**

Robinhood returns decimal strings and fractional quantities to six places.
Binary floating point loses money at that precision and the error compounds
through P&L attribution. Cost: more verbose code. Accepted.

---

### D-002 — Timezone-aware UTC everywhere; naive datetimes rejected at the boundary
**2026-09-01 · Accepted**

`ensure_aware()` raises on a naive datetime rather than assuming UTC or local.
A naive-datetime bug in a trading system is wrong by an hour twice a year and
silently corrupts every point-in-time claim. Market-day reasoning converts to
US/Eastern via `zoneinfo`. DST is pinned by tests on both 2026 transitions.

---

### D-003 — Freshness measured from `event_time`, not `retrieval_time`
**2026-09-01 · Accepted**

A quote fetched one second ago whose last tick was ten minutes old is ten
minutes stale. Measuring from retrieval would let a frozen feed look perpetually
fresh — the exact failure mode of "HTTP 200 but stale payload".

---

### D-004 — The pipeline is enforced by a gate ledger, not by convention
**2026-09-01 · Accepted**

"No stage may be skipped" is unenforceable as documentation. `GateLedger`
records each stage's verdict, rejects out-of-order and repeated records, and
refuses submission unless every pre-submission stage passed. The threat model is
not a malicious developer; it is a refactor that reorders calls or an early
return that bypasses sizing.

---

### D-005 — Risk policy may be tightened at runtime but never loosened
**2026-09-01 · Accepted**

`RiskPolicy.tighten()` checks the direction of every changed field against a
table of which way is restrictive, and raises on any loosening. There is
deliberately no `loosen()`. Raising a hard limit requires editing
`config/risk_policy.yaml`, which leaves a git diff. This is what makes "a
strategy cannot raise its own risk limits" a property rather than a promise.

---

### D-006 — Long-only, because the broker says so
**2026-09-01 · Accepted (forced)**

`trading://feature-availability` states short selling requires a *non-agentic*
account with margin. Options, crypto, and futures are app-only. The hedge engine
is therefore restricted to cash reduction and long inverse/defensive ETFs. This
was going to be a v1 scoping choice; it is instead a hard constraint, and
leveraged/inverse ETF decay must be modelled explicitly.

---

### D-007 — How the Python process reaches the broker — **RESOLVED**
**2026-09-01 opened · 2026-09-02 resolved: option 2, direct MCP client**

Robinhood authenticates through the Claude MCP session. The MCP tools are
available to the agent, **not** to the `jarvis` Python process, which has no
Robinhood credentials and must never be given any.

Consequences: `jarvis health` cannot probe the broker and honestly reports
`NOT_CHECKED` rather than inventing a status; and a 24/7 autonomous loop cannot
currently place an order from a standalone Python service.

Options, none yet chosen:

1. **Agent-in-the-loop execution.** A Claude Code session runs the operational
   loop and calls MCP tools; Python owns strategy, risk, and journaling. Honest
   about where authority lives, but ties 24/7 operation to a live agent session.
2. **Local MCP client in Python.** The process speaks MCP directly to the
   Robinhood server with its own OAuth. Gives true headless 24/7 operation;
   requires verifying that the server supports an independent client and that
   the OAuth flow can be completed and refreshed outside Claude.
3. **Hybrid.** Python runs continuously and produces fully gated, risk-approved
   proposals; a thin bridge submits them. Keeps determinism in Python, but the
   bridge becomes the trust boundary and must not be able to invent orders.

**Resolution (2026-09-02): option 2. Verified by probing the endpoint.**

`https://agent.robinhood.com/mcp/trading` returns 401 with a spec-compliant
`WWW-Authenticate: Bearer resource_metadata=...` header, and its discovery
documents show:

    registration_endpoint   https://agent.robinhood.com/oauth/trading/register
    authorization_endpoint  https://robinhood.com/oauth
    token_endpoint          https://api.robinhood.com/oauth2/token/
    grant_types_supported   ["authorization_code", "refresh_token"]
    code_challenge_methods  ["S256"]
    token_endpoint_auth     ["none"]

Three properties matter. **Dynamic client registration** means JARVIS registers
itself; there is no manual app-registration step and no shared client secret.
**PKCE with a public client** is the correct shape for a local application.
**Refresh-token grant** means one browser authorization yields credentials that
renew indefinitely, which is what makes genuine headless 24/7 operation possible.

So the Python process becomes a first-class MCP client in its own right. The
operating model is therefore:

- Python owns strategy, risk, sizing, reconciliation, journaling, and the broker
  connection. Determinism stays where it belongs.
- No Claude session is required for the system to run or to trade.
- No Robinhood password, PIN, or MFA secret ever enters JARVIS. Authorization is
  a browser OAuth flow the operator performs once.
- Tokens are secrets: they go to the OS keyring, never to `.env` and never to git.

This retains the safety properties that made option 3 attractive without the
bridge becoming a second trust boundary.

Phase 2 is unblocked. It remains true that no order may be placed until the
execution engine, reconciliation, and a validated strategy exist.

---

### D-008 — Conservative PDT assumption until verified
**2026-09-01 · Accepted (provisional)**

The agentic account is `limited_margin` at ~$1.5k. Rather than assume PDT does
not apply, the risk policy enforces 3 day trades per 5 business days. The
research consequence is significant and deliberate: **5–60 minute horizons are
largely untradeable at this account size**, so strategy research should
prioritise multi-day horizons until PDT treatment is verified empirically.

---

### D-009 — Duplicate detection requires entity agreement
**2026-09-01 · Accepted (bug found by test)**

Initially, an identical headline fingerprint short-circuited to "duplicate"
before tickers were compared. Boilerplate headlines ("Company beats earnings
expectations") are common across unrelated issuers, so this would have merged
two different companies' events — losing one and manufacturing corroboration for
the other. Now textual similarity and entity agreement are both required when
both events name tickers.

---

### D-010 — GDELT gets long timeouts and extra retries
**2026-09-01 · Accepted (measured)**

Measured: 20–35s to answer a 1-record query, and intermittent connection
refusals — observed failing and succeeding on back-to-back identical requests.
An initial IPv6 hypothesis was wrong; the pattern reproduced in both sync and
async. GDELT is a background radar, never on the execution path, so it gets a
90s timeout and 3 retries. A GDELT outage must never block a decision.

---

### D-011 — `OrderIntent` raises exactly one exception type
**2026-09-01 · Accepted**

Pydantic wraps validator errors in `ValidationError`, which would force the
execution engine to catch a library exception to handle a domain rule.
`OrderIntent.__init__` re-raises as `OrderValidationError`. Invalid orders
remain unconstructible.

---

### D-012 — A health check must exercise a data endpoint, not just auth
**2026-09-02 · Accepted (found by validation)**

The Tiingo client was based on `https://api.tiingo.com/api`. The `/api/test/`
probe returned 200, so health reported CONNECTED — while every data endpoint
404'd, because Tiingo serves data from `/tiingo/...` off the host root and only
the probe lives under `/api`.

A green health check with no reachable data is worse than no health check: it
converts an obvious failure into a silent one. The Tiingo probe now also pulls a
real daily record and reports DEGRADED if auth succeeds but data does not, and
`tests/unit/test_provider_urls.py` pins every provider base URL offline.

Generalised rule: a connectivity probe that touches a different path prefix than
the real calls proves nothing about the real calls.

---

### D-013 — Survivorship bias is addressable but not free
**2026-09-02 · Accepted (measured)**

Tiingo Power does retain delisted securities: TWTR (endDate 2022-10-28) and ATVI
(endDate 2023-10-13) are both fully retrievable. That answers the top open
question from session 1 favourably.

But bankruptcies are renamed with a Q suffix. `SIVB` and `FRC` both 404, while
`SIVBQ` and `FRCB` return full history — and both report an endDate of today,
because they still quote as bankrupt shells, so endDate is not a reliable
delisting marker. Pre-2010 failures are worse: `LEHMQ` and `ENRNQ` return
metadata with no price history at all.

Consequence: a point-in-time universe cannot be reconstructed from today's
ticker list. Doing it properly requires a historical ticker-change and
constituent map that JARVIS does not have. Until then, every cross-sectional
backtest must record its universe-construction method and be treated as
optimistic by an unquantified amount. This is the top open research risk.

---

### D-014 — ALFRED vintages are mandatory in research, not optional
**2026-09-02 · Accepted (measured)**

Real GDP for 2020-Q1 reads 19,010.848 as known on 2020-09-01 and 20,709.212 as
revised today — a 9% difference on the same quarter.

Any backtest reading today's macro series is reading numbers nobody had at the
time, and every macro-conditioned strategy will look better than it was.
`FredClient.get_observations(vintage=...)` is required in research; a live
regime read may omit it.

---

### D-015 — Point-in-time universes screen on liquidity, never on exchange
**2026-09-02 · Accepted (measured)**

Tiingo's supported-ticker file carries every symbol it serves with listing and
delisting dates. Measured: 101,286 USD rows, of which 41.4% have already ended.
A universe built from live names alone therefore discards four securities in ten,
and the discarded ones are disproportionately the failures a strategy needed to
avoid.

The file's `exchange` column is the security's *current* venue, not its venue on
the date being tested. SVB appears as `SIVBQ` on `PINK` spanning 1990-2026, but
it traded on NASDAQ until it failed in March 2023. Screening a 2015 universe for
"NASDAQ and NYSE" would silently drop it, and every other company that later
collapsed to the pink sheets -- survivorship bias reintroduced through the back
door. `listed_on()` therefore refuses an exchange filter for historical dates
unless the caller explicitly opts in for a present-day screen.

Foreign venues are a different case and are excluded. A US listing does not fall
onto the Shanghai exchange, so removing SHGB/SHE/LSE rows removes unrelated
securities rather than survivors. This must be done by venue rather than by
currency, because Shanghai B-shares are quoted in USD and would otherwise sit
inside a US universe -- as they did, until the CLI output made it obvious.

Liquidity screening computed point-in-time from cached bars is the correct
substitute for exchange tiering, and is where universe construction goes next.

Residual limit: `LEHMQ`, `WAMUQ`, and `ENRNQ` are absent from the source
entirely, so backtests before roughly 2010 carry irreducible survivorship bias.
`RESEARCH_START_FLOOR` marks that boundary and `research_floor_warning()` says so
out loud.

---

### D-016 — JARVIS authenticates to the broker as its own OAuth client
**2026-09-02 · Accepted**

Implements the D-007 resolution. Dynamic client registration, PKCE S256, a
loopback redirect bound to 127.0.0.1, RFC 8707 resource binding so a leaked
token cannot be replayed against another resource, and refresh with a five
minute margin so a token cannot die mid-call.

Tokens live in the OS keyring rather than `.env`. The distinction is that `.env`
holds configuration the operator types, while these are machine-issued bearer
credentials with real authority over real money -- one careless `git add -A`
away from publication if they sat in the repo.

No password, PIN, or MFA secret ever reaches JARVIS; authorization happens on
Robinhood's own domain.

The MCP client additionally refuses every write tool unless constructed with
`allow_writes=True`. That is not the real safety boundary -- the Execution
Engine and RiskManager are -- but it means a read-only component that acquires a
client cannot place an order by accident.

---

### D-017 — Screens are computed strictly before the as-of date
**2026-09-02 · Accepted**

`LiquidityScreen._window` takes bars with `date < as_of`, not `<=`. On the
morning of D a strategy has D-1's close and nothing more; including D's own bar
would let a screen consult the session it is about to trade into, and the
resulting candidate list could not have been built at the time.

Tested directly: the final bar is given a wildly different close, and the screen
must still report the prior one.

Liquidity screening is also the substitute for exchange tiering promised in
D-015. Median dollar volume as it stood on the day carries no hindsight; the
listing venue recorded against a security does.

---

### D-018 — A backtest must reconcile its trade ledger against its equity curve
**2026-09-02 · Accepted (two bugs found)**

The engine passed 22 tests, produced plausible equity curves, and was wrong.
Asking one question exposed it: does realised P&L plus open positions explain
the change in equity? It did not, by $99,000 on a $10,000 account.

Two causes.

`BarRepository.read` adjusts the close and leaves open, high and low raw. That
is correct for a screen, which reads as-traded prices, and catastrophic for a
simulation, which fills at the open. A position held through NVDA's 2024
ten-for-one split recorded a fictitious $4,309 loss, and every split in a
1,232-name universe did the same. All price columns are now scaled by the same
close-derived factor, so share counts stay constant through a split.

Trims realised P&L without recording a trade. 178 partial exits, $389,000 of
realised P&L, absent from the ledger -- so expectancy, win rate, profit factor
and every Monte Carlo simulation ran on a fraction of the trades while looking
complete.

Neither bug was visible in the headline return, which is the point. The
reconciliation identity is now a test, because it is the only check that
compares two independently-computed views of the same money.

---

### D-019 — The backtest enforces the live liquidity cap
**2026-09-02 · Accepted**

The RiskManager caps participation at a fraction of average dollar volume; the
backtest did not. A backtest able to take positions the live system would refuse
does not produce optimistic results, it produces unachievable ones, and the gap
widens exactly as the account compounds and position sizes grow.

The cap does not currently bind at this account size, which is the right outcome
for a constraint that exists to catch the case where it would.

---

### D-020 — Monte Carlo resamples returns, never dollar P&Ls
**2026-09-02 · Accepted (third accounting bug)**

The suite reported a -197% drawdown and a 58% risk of ruin for a strategy that
never lost money. Both were arithmetic artefacts.

Reshuffling absolute dollar P&Ls assumes a constant position size. A strategy
that compounded $10,000 into $228,000 has late trades twenty times the size of
early ones, so replaying them against a fixed $10,000 base drives simulated
equity negative -- and a long-only position cannot lose more than it cost.

Trades are now resampled as fractional returns applied to a position weight of
current equity, so paths compound the way the real one did and are bounded below
by zero. Cost perturbation is charged in basis points rather than dollars per
trade, so the penalty scales with the trade as it actually would.

A test now asserts the bound directly: no simulated path may report a drawdown
or total return below -100%, or a negative final equity. The previous verdict
would have condemned a strategy on broken arithmetic, which is the same failure
as endorsing one on broken arithmetic and no more acceptable.

Three accounting bugs have now been found in the research stack, all by checking
an identity rather than by reading code: splits misread as losses, trims missing
from the ledger, and this. Each produced plausible-looking numbers.
