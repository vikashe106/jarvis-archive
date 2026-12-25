"""The RiskManager: deterministic, unconditional veto authority.

Nothing in this module consults a model or a language model. Every check is
arithmetic against `config/risk_policy.yaml` and broker-reported state, so the
same inputs always produce the same verdict and the verdict can be reproduced
from the audit log months later.

The manager can only ever do three things to a proposal: approve it, shrink it,
or kill it. It has no path to enlarge a position, and no caller can override a
rejection -- there is no `force` parameter anywhere in this file, by design.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from decimal import Decimal

from jarvis.core.clock import (
    current_session,
    ensure_aware,
    regular_session_window,
    utc_now,
)
from jarvis.core.enums import (
    MarketSession,
    RiskVerdict,
    SignalDirection,
    StrategyState,
    TradingMode,
)
from jarvis.core.market import PriceBook, Quote, Tradability
from jarvis.core.portfolio import PortfolioState
from jarvis.core.regime import RegimeState
from jarvis.core.signals import RiskDecision, TradeSignal
from jarvis.core.strategy import StrategyDefinition
from jarvis.providers.broker.sectors import (
    UNKNOWN_GROUP,
    industry_store,
    sector_store,
)
from jarvis.providers.etf_sectors import DIVERSIFIED, fund_sector
from jarvis.risk.beta import portfolio_beta
from jarvis.risk.breakers import RiskState
from jarvis.risk.clusters import cluster_exposure
from jarvis.risk.options import is_option_symbol
from jarvis.risk.policy import RiskPolicy

ZERO = Decimal("0")

# Leveraged and inverse ETFs reset daily, so their multi-day return is path
# dependent and decays in choppy markets. This list is deliberately incomplete
# and conservative; unknown-but-leveraged names should be added as encountered.
LEVERAGED_ETFS = frozenset(
    {
        "TQQQ", "SQQQ", "SPXL", "SPXS", "UPRO", "SPXU", "SOXL", "SOXS",
        "TNA", "TZA", "FAS", "FAZ", "LABU", "LABD", "NUGT", "DUST",
        "YINN", "YANG", "UDOW", "SDOW", "TMF", "TMV", "BOIL", "KOLD",
        "UVXY", "SVXY", "VIXY", "TSLL", "NVDL", "CONL",
    }
)

# Broad inverse and defensive instruments permitted for hedging. Long-only
# hedging is a constraint, not a choice: agentic accounts cannot short.
INVERSE_ETFS = frozenset({"SH", "PSQ", "RWM", "DOG", "SQQQ", "SPXS", "SDS"})


def is_crypto_symbol(symbol: str) -> bool:
    """Whether a symbol is a crypto pair rather than an equity.

    Deliberately narrow. Only the broker's pair format -- a fiat quote suffix,
    as in `BTC-USD` -- counts. Matching bare tickers against a list of coin
    names would be actively harmful: ETH is Ethan Allen Interiors on the NYSE
    and ARB, APE and LINK have all been equity tickers. Refusing a legitimate
    equity because its ticker resembles a coin is a worse failure than the one
    this guards against, since the broker offers no crypto through MCP at all
    and such an order would be rejected downstream anyway.
    """
    cleaned = symbol.strip().upper()
    return any(cleaned.endswith(suffix) for suffix in ("-USD", "-USDC", "-USDT"))


class RiskManager:
    """Evaluates proposals against the hard risk envelope."""

    def __init__(
        self,
        policy: RiskPolicy,
        state: RiskState | None = None,
        *,
        trading_mode: TradingMode = TradingMode.SHADOW,
        live_capital_limit: Decimal | None = None,
    ) -> None:
        self.policy = policy
        self.state = state if state is not None else RiskState()
        self.trading_mode = trading_mode
        self.live_capital_limit = live_capital_limit

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def sector_of(symbol: str, declared: str | None = None) -> str:
        """The sector bucket a symbol belongs in, for concentration purposes.

        A fund's mandate wins over any SIC-derived label, because SIC describes
        what a company does and a fund does not do anything -- it holds things
        that do. EDGAR files the sector SPDRs under investment offices or under
        nothing, so XLE would otherwise be UNKNOWN rather than Energy.

        Precedence is fund mandate, then an explicitly declared sector, then the
        cached broker classification. The mandate wins because it is a statement
        about what the instrument holds; a declared sector wins over the cache
        because a caller passing one has said something the cache cannot know.

        Everything unrecognised stays UNKNOWN and is treated as its own bucket
        rather than skipped. Ignoring what cannot be classified would let a book
        concentrate entirely in the population the classifier could not
        identify, which is the population most likely to be unusual.

        The cache may be empty -- it is populated by a separate refresh, not by
        a network call on the decision path. A risk limit that needed the
        network to know which bucket a position is in would fail exactly when
        the network did. Empty means UNKNOWN, which is the conservative
        behaviour this had before the cache existed.
        """
        mandate = fund_sector(symbol)
        if mandate is not None:
            return mandate
        if declared and declared.strip():
            return declared.strip()
        return sector_store().get(symbol) or "UNKNOWN"

    @staticmethod
    def industry_of(symbol: str, declared: str | None = None) -> str:
        """The industry bucket a symbol belongs in, one level below sector.

        A fund's mandate answers at sector granularity and that is deliberate:
        every energy ETF is the same bet whatever industries it holds, and
        splitting them apart would let a book buy four of them.

        For ordinary equities the SIC description already stored beside the
        sector map is the label -- 397 of them across the universe, which is a
        usable granularity. Anything unclassified stays UNKNOWN and, unlike the
        sector check, is skipped rather than bucketed: at this granularity the
        unclassified population is large and diverse, and capping it as one
        industry would refuse ordinary books for a concentration that is an
        artefact of the classifier.
        """
        mandate = fund_sector(symbol)
        if mandate is not None:
            return mandate
        if declared and declared.strip():
            return declared.strip()
        return industry_store().get(symbol) or UNKNOWN_GROUP

    def _exposure_by_sector(self, portfolio: PortfolioState) -> dict[str, Decimal]:
        """Held market value grouped by the *same* classifier the candidate uses.

        Not `portfolio.exposure_by("sector")`. That reads `Position.sector`,
        which the broker adapter never populates, so every holding grouped under
        "unknown" while the candidate resolved to "Energy" -- and
        `by_sector.get("Energy")` was therefore always zero. The limit computed
        the new position against an empty bucket and could never accumulate.

        Fixing `sector_of` in an earlier commit corrected the classifier and left
        this seam wrong, which is the same failure mode as an unfed limit, one
        layer further down.
        """
        out: dict[str, Decimal] = {}
        for position in portfolio.positions:
            market_value = position.market_value or ZERO
            if market_value == ZERO:
                continue
            key = self.sector_of(position.symbol, position.sector)
            out[key] = out.get(key, ZERO) + market_value
        return out

    def _exposure_by_industry(self, portfolio: PortfolioState) -> dict[str, Decimal]:
        out: dict[str, Decimal] = {}
        for position in portfolio.positions:
            market_value = position.market_value or ZERO
            if market_value == ZERO:
                continue
            key = self.industry_of(position.symbol, position.industry)
            out[key] = out.get(key, ZERO) + market_value
        return out

    def _session_blackout(self, now: dt.datetime) -> str | None:
        """Whether `now` falls in the opening or closing blackout.

        Returns the reason to refuse, or None. Both windows are measured from
        the session's real boundaries rather than from clock constants, so the
        13:00 ET half-days after Thanksgiving and at Christmas are handled: a
        hard-coded 15:50 cutoff would sit almost three hours after the close on
        those days and gate nothing at all.

        Outside a trading day this returns None rather than a refusal. The
        session check above has already dealt with that, and duplicating it here
        would report the wrong reason.
        """
        window = regular_session_window(now.date())
        if window is None:
            return None

        opening = self.policy.sessions.no_entry_first_minutes
        closing = self.policy.sessions.no_entry_last_minutes

        if opening > 0 and now < window.start + dt.timedelta(minutes=opening):
            return (
                f"within the first {opening} minutes of the session; the open is "
                "price discovery after an overnight of accumulated orders and "
                "carries the widest spreads of the day"
            )
        if closing > 0 and window.end - dt.timedelta(minutes=closing) < now <= window.end:
            return (
                f"within the last {closing} minutes of the session; the closing "
                "auction is no place to open a position that could wait until "
                "tomorrow"
            )
        # Past the close is not "within the last ten minutes". The session check
        # above already refuses it, and reporting the blackout reason here would
        # give the audit log the wrong cause -- which matters, because the
        # journal exists to record the most fundamental reason a trade did not
        # happen.
        return None

    def _earnings_inside_holding_period(
        self,
        next_earnings_at: dt.datetime | None,
        now: dt.datetime,
        horizon: dt.timedelta | None,
    ) -> str | None:
        """Whether the intended holding period contains a scheduled report.

        This is the check that bites, and `_earnings_blackout` above is the one
        that reads well. Measured against the live broker calendar on
        2026-09-05, the 24h window refuses 0.0% of the 3,618-name liquid
        universe: a report after tomorrow's close is 25 hours out, and a
        position opened this afternoon on a 2-20 day thesis is held straight
        through it. An hours-based window answers an intraday question that
        this system does not ask.

        Both are kept. They fail differently -- the hours window still catches
        a report on a signal carrying no horizon at all -- and a risk check
        that is merely redundant costs nothing.

        Unknown horizon does not block. A signal with no stated holding period
        has not made a claim this check can test, and inventing one would be
        enforcing a number nobody chose.
        """
        events = self.policy.events
        if not events.block_earnings_inside_holding_period:
            return None
        if next_earnings_at is None or horizon is None:
            return None
        if horizon <= dt.timedelta(0):
            return None

        capped = min(horizon, dt.timedelta(days=events.max_earnings_horizon_days))
        delta = ensure_aware(next_earnings_at) - now
        if not dt.timedelta(0) <= delta <= capped:
            return None

        days = capped.total_seconds() / 86400
        return (
            f"a scheduled earnings report lands in {delta.total_seconds() / 86400:.1f} "
            f"days, inside the {days:.1f}-day intended holding period; the "
            "position would be carried through a binary event this system has no "
            "view on, and stops here do not run outside regular hours"
        )

    def _earnings_blackout(
        self, next_earnings_at: dt.datetime | None, now: dt.datetime
    ) -> str | None:
        """Whether an earnings report is too close to open a position.

        `None` for `next_earnings_at` means the date is unknown, and this
        returns None -- the check is recorded as consulted but does not refuse.
        That is a deliberate and uncomfortable choice, so it is stated plainly:
        no earnings feed is wired into the pipeline yet, and refusing every
        entry whose earnings date is unknown would block everything rather than
        enforce anything. The honest position is that this limit is enforceable
        and not yet fed, which is a data gap rather than a policy one.

        A past earnings date does not block. The risk is holding *through* the
        report, and yesterday's report is information the market already has.
        """
        if next_earnings_at is None:
            return None
        hours = self.policy.events.block_entry_hours_before_earnings
        if hours <= 0:
            return None
        delta = ensure_aware(next_earnings_at) - now
        if dt.timedelta(0) <= delta <= dt.timedelta(hours=hours):
            return (
                f"earnings in {delta.total_seconds() / 3600:.1f}h, inside the "
                f"{hours}h blackout; a report gaps overnight and stops here are "
                "regular-hours only, so the position would be unprotected across "
                "exactly the moment that matters"
            )
        return None

    @staticmethod
    def _reject(reasons: Sequence[str], consulted: Sequence[str]) -> RiskDecision:
        return RiskDecision(
            verdict=RiskVerdict.REJECTED,
            reasons=tuple(reasons),
            limits_consulted=tuple(consulted),
        )

    def is_leveraged(self, symbol: str) -> bool:
        return symbol.upper() in LEVERAGED_ETFS

    # -- the gate ---------------------------------------------------------

    def evaluate_entry(
        self,
        signal: TradeSignal,
        strategy: StrategyDefinition,
        portfolio: PortfolioState,
        regime: RegimeState,
        quote: Quote,
        tradability: Tradability | None = None,
        book: PriceBook | None = None,
        *,
        avg_dollar_volume: Decimal | None = None,
        day_trades_used: int = 0,
        signal_sector: str | None = None,
        next_earnings_at: dt.datetime | None = None,
        unverified_high_severity: bool = False,
        clock_drift_seconds: float | None = None,
        now: dt.datetime | None = None,
    ) -> RiskDecision:
        """Approve, resize, or reject a proposed new entry.

        Checks run cheapest-and-most-fatal first so that the audit log records
        the most fundamental reason a trade did not happen, rather than an
        incidental one discovered later in the chain.
        """
        now = now or utc_now()
        reasons: list[str] = []
        consulted: list[str] = []

        if signal.direction is not SignalDirection.LONG and signal.direction is not SignalDirection.HEDGE:
            return self._reject(
                [f"evaluate_entry called with non-entry direction {signal.direction}"],
                consulted,
            )

        # --- 1. Master authorization ------------------------------------
        consulted.append("trading_mode")
        if self.trading_mode is TradingMode.DISABLED:
            return self._reject(["execution is disabled"], consulted)

        # --- 1a. Instrument type ----------------------------------------
        #
        # `allow_options: false` has sat in risk_policy.yaml since the first
        # commit and nothing read it, which is the same shape of gap as
        # `max_sector_pct` -- a flag that gives assurance and enforces nothing.
        # An OCC-format symbol reaching this point would have been sized and
        # gated as though it were 100 shares of stock, when one contract
        # controls 100 shares and its whole premium is routinely lost.
        #
        # Refused even when the flag is on. `jarvis/risk/options.py` models
        # assignment, collateral, expiry and pin risk, but `TradeSignal` carries
        # no strike, expiry or right, so there is nothing here for that model to
        # read. Enabling the flag without extending the signal would let an
        # option through with the equity envelope applied to it, which is worse
        # than refusing.
        consulted.append("allow_options")
        if is_option_symbol(signal.symbol):
            allowed = self.policy.broker.allow_options
            return self._reject(
                [
                    f"{signal.symbol} is an option contract and this path only "
                    "sizes equities"
                    + (
                        "; allow_options is false in risk_policy.yaml"
                        if not allowed
                        else "; allow_options is true, but TradeSignal carries no "
                        "strike, expiry or right, so OptionRiskModel has nothing "
                        "to evaluate. Extend the signal before enabling this."
                    )
                ],
                consulted,
            )

        # --- 1b. Crypto --------------------------------------------------
        #
        # `allow_crypto: false` is the third instrument flag that enforced
        # nothing. The broker exposes no crypto through MCP, so this is belt
        # and braces rather than the only line of defence -- but a flag that
        # gives assurance and is read by nothing is the pattern this pass
        # exists to remove, and the equity sizing envelope means nothing
        # applied to a pair that trades 24/7 with no session and no stop.
        consulted.append("allow_crypto")
        if is_crypto_symbol(signal.symbol):
            return self._reject(
                [
                    f"{signal.symbol} is a crypto pair; allow_crypto is "
                    f"{str(self.policy.broker.allow_crypto).lower()} and this "
                    "path sizes equities against a session, a spread and a "
                    "stop, none of which a 24/7 pair has"
                ],
                consulted,
            )

        # --- 1c. Clock drift ---------------------------------------------
        #
        # `max_clock_drift_seconds` is the last unread field in the freshness
        # section, and it undermines every other one. Quote age, portfolio age
        # and regime age are all computed as `now - timestamp` against the
        # local clock. If that clock is wrong, all three are wrong together,
        # and the dangerous direction is silent: a slow clock makes a stale
        # quote look fresh, so a trade gets priced off a quote that has already
        # moved. A fast clock only makes fresh data look stale and blocks
        # trading, which is why the check is on the absolute value but the sign
        # is reported.
        #
        # Unknown drift does not block. No request has been made yet, or the
        # server sent no `Date`; refusing on that would be refusing for lack of
        # a measurement rather than because of one.
        consulted.append("clock_drift")
        if clock_drift_seconds is not None:
            limit = self.policy.freshness.max_clock_drift_seconds
            if abs(clock_drift_seconds) > limit:
                direction = "ahead of" if clock_drift_seconds > 0 else "behind"
                return self._reject(
                    [
                        f"local clock is {abs(clock_drift_seconds):.1f}s "
                        f"{direction} the broker's, beyond the {limit}s limit; "
                        "every freshness check is computed against this clock, "
                        "so quote, portfolio and regime ages are all unreliable"
                    ],
                    consulted,
                )

        # --- 2. Breakers and kill switch --------------------------------
        consulted.append("circuit_breakers")
        if self.state.new_risk_blocked(now):
            return self._reject(
                [
                    "new risk blocked: " + "; ".join(self.state.blocking_reasons(now)),
                ],
                consulted,
            )

        # --- 3. Strategy authorization ----------------------------------
        consulted.append("strategy_state")
        if self.trading_mode is TradingMode.LIVE:
            if strategy.state is not StrategyState.APPROVED_LIVE:
                return self._reject(
                    [
                        f"strategy {strategy.key} is {strategy.state}, not "
                        "APPROVED_LIVE; only approved strategies may trade live"
                    ],
                    consulted,
                )
            if strategy.capital_limit_usd <= ZERO:
                return self._reject(
                    [f"strategy {strategy.key} has no allocated capital"],
                    consulted,
                )

        # --- 4. Reconciliation ------------------------------------------
        consulted.append("reconciliation")
        if not portfolio.reconciled:
            return self._reject(
                ["portfolio state is not reconciled with the broker"], consulted
            )

        if portfolio.unpriced_positions:
            return self._reject(
                ["missing position marks: " + ", ".join(portfolio.unpriced_positions)], consulted
            )

        # --- 5. Data freshness ------------------------------------------
        consulted.append("freshness")
        quote_age = quote.provenance.age(now).total_seconds()
        if quote_age > self.policy.freshness.max_quote_age_seconds:
            return self._reject(
                [
                    f"quote for {signal.symbol} is {quote_age:.1f}s old, limit "
                    f"{self.policy.freshness.max_quote_age_seconds}s"
                ],
                consulted,
            )
        portfolio_age = portfolio.provenance.age(now).total_seconds()
        if portfolio_age > self.policy.freshness.max_portfolio_age_seconds:
            return self._reject(
                [
                    f"portfolio state is {portfolio_age:.1f}s old, limit "
                    f"{self.policy.freshness.max_portfolio_age_seconds}s"
                ],
                consulted,
            )
        regime_age = regime.provenance.age(now).total_seconds()
        if regime_age > self.policy.freshness.max_regime_age_seconds:
            return self._reject(
                [f"regime state is {regime_age:.1f}s old"], consulted
            )

        # --- 6. Session --------------------------------------------------
        consulted.append("session")
        session = current_session(now)
        if session not in self.policy.sessions.allow_entries:
            return self._reject(
                [f"entries are not permitted in session {session}"], consulted
            )

        # The opening and closing minutes, which the policy has excluded since
        # the first commit and nothing checked. They are the widest-spread
        # windows of the day: the open is price discovery after an overnight of
        # accumulated orders, and the close is the auction. On an account whose
        # entire research problem is a 5.5bps gap between edge and cost, paying
        # an auction spread to be five minutes earlier is the wrong trade.
        #
        # Measured against the real session boundaries, so the 13:00 half-days
        # are handled -- a fixed 15:50 cutoff would be 2h50m after the close on
        # those days and would gate nothing.
        blackout = self._session_blackout(now)
        if blackout:
            return self._reject([blackout], consulted)

        # --- 6b. Event risk ----------------------------------------------
        #
        # `block_entry_hours_before_earnings` and
        # `block_on_unverified_high_severity` have sat in risk_policy.yaml since
        # the first commit with nothing reading either.
        #
        # Earnings are the defining risk of a 2-20 day hold. A report inside the
        # holding period is a coin flip on a number nobody in this system has an
        # opinion about, it routinely gaps 10-20% overnight, and stops at this
        # broker are regular-hours only -- so the position is unprotected across
        # exactly the moment that matters.
        consulted.append("event_risk")
        earnings_block = self._earnings_blackout(next_earnings_at, now)
        if earnings_block:
            return self._reject([earnings_block], consulted)
        horizon_block = self._earnings_inside_holding_period(
            next_earnings_at,
            now,
            signal.horizon or strategy.holding_horizon,
        )
        if horizon_block:
            return self._reject([horizon_block], consulted)
        if unverified_high_severity and self.policy.events.block_on_unverified_high_severity:
            return self._reject(
                [
                    "an unverified high-severity story is outstanding on "
                    f"{signal.symbol}; entering on an unconfirmed report is "
                    "taking a position on whether the report is true"
                ],
                consulted,
            )

        # --- 7. Regime ---------------------------------------------------
        consulted.append("regime")
        if not regime.is_actionable:
            return self._reject(
                ["market regime is UNKNOWN; new risk blocked"], consulted
            )
        if not regime.permits_new_risk:
            return self._reject(
                [f"regime {regime.label} does not permit new risk"], consulted
            )
        if not strategy.permits_regime(regime.label):
            return self._reject(
                [
                    f"strategy {strategy.key} is not permitted in regime "
                    f"{regime.label}"
                ],
                consulted,
            )

        # --- 8. Broker tradability ---------------------------------------
        consulted.append("tradability")
        if tradability is not None and not tradability.is_open_for_business:
            return self._reject(
                [f"broker reports {signal.symbol} is not tradable"], consulted
            )
        if signal.direction is SignalDirection.LONG and not self.policy.broker.allow_short_selling:
            pass  # long entry, nothing to check
        if quote.state.lower() != "active":
            return self._reject(
                [f"{signal.symbol} quote state is {quote.state}"], consulted
            )

        # --- 9. Duplicate exposure ---------------------------------------
        consulted.append("duplicate_position")
        if portfolio.has_position(signal.symbol):
            return self._reject(
                [
                    f"already holding {signal.symbol}; adding to an existing "
                    "position requires an explicitly validated pyramiding rule"
                ],
                consulted,
            )

        # --- 10. Liquidity and price quality ------------------------------
        consulted.append("liquidity")
        price = quote.effective_price or quote.mid
        if price is None or price <= ZERO:
            return self._reject([f"no usable price for {signal.symbol}"], consulted)
        if price < self.policy.liquidity.min_price_usd:
            return self._reject(
                [
                    f"{signal.symbol} price {price} below minimum "
                    f"{self.policy.liquidity.min_price_usd}"
                ],
                consulted,
            )
        if quote.is_crossed:
            return self._reject([f"{signal.symbol} book is crossed"], consulted)
        spread_bps = quote.spread_bps
        if spread_bps is None:
            return self._reject(
                [f"no two-sided market for {signal.symbol}"], consulted
            )
        if spread_bps > self.policy.liquidity.max_spread_bps:
            return self._reject(
                [
                    f"{signal.symbol} spread {spread_bps:.1f}bps exceeds limit "
                    f"{self.policy.liquidity.max_spread_bps}bps"
                ],
                consulted,
            )
        if (
            avg_dollar_volume is not None
            and avg_dollar_volume < self.policy.liquidity.min_avg_dollar_volume_usd
        ):
            return self._reject(
                [
                    f"{signal.symbol} average dollar volume {avg_dollar_volume} "
                    f"below minimum {self.policy.liquidity.min_avg_dollar_volume_usd}"
                ],
                consulted,
            )

        # --- 11. Edge must survive costs ----------------------------------
        consulted.append("expected_edge")
        if signal.expected_edge_bps is None:
            return self._reject(
                ["signal does not quantify expected edge"], consulted
            )
        cost_bps = self.policy.costs.estimate_cost_bps(
            spread_bps=spread_bps,
            notional=price,
            avg_dollar_volume=avg_dollar_volume,
            is_sell=False,
            extended_hours=session is not MarketSession.REGULAR,
        )
        # Round trip: pay costs entering and exiting.
        net_edge_bps = signal.expected_edge_bps - (cost_bps * 2)
        if net_edge_bps < self.policy.per_trade.min_expected_edge_bps:
            return self._reject(
                [
                    f"net edge {net_edge_bps:.1f}bps after {cost_bps * 2:.1f}bps "
                    f"round-trip costs is below the minimum "
                    f"{self.policy.per_trade.min_expected_edge_bps}bps; holding "
                    "cash is preferable"
                ],
                consulted,
            )

        # --- 12. Stop and reward/risk -------------------------------------
        consulted.append("exit_plan")
        exit_plan = signal.exit_plan
        if exit_plan is None or exit_plan.stop_price is None:
            return self._reject(
                ["entry has no protective stop defined"], consulted
            )
        risk_per_share = exit_plan.risk_per_share(price)
        if risk_per_share is None or risk_per_share <= ZERO:
            return self._reject(["stop distance is zero or invalid"], consulted)
        rr = exit_plan.reward_risk(price)
        if rr is not None and rr < self.policy.per_trade.min_reward_risk_ratio:
            return self._reject(
                [
                    f"reward/risk {rr:.2f} below minimum "
                    f"{self.policy.per_trade.min_reward_risk_ratio}"
                ],
                consulted,
            )

        # --- 13. Sizing ----------------------------------------------------
        consulted.append("position_sizing")
        account_value = portfolio.total_value
        if account_value <= ZERO:
            return self._reject(["account value is zero or unknown"], consulted)

        # Risk-based size: lose at most max_risk_pct if the stop is hit.
        risk_budget = account_value * self.policy.per_trade.max_risk_pct
        qty_by_risk = risk_budget / risk_per_share

        # Concentration cap.
        qty_by_concentration = (
            account_value * self.policy.per_trade.max_position_pct
        ) / price

        # Strategy allocation.
        qty_by_strategy = (
            strategy.capital_limit_usd / price
            if strategy.capital_limit_usd > ZERO
            else qty_by_concentration
        )

        # Operator capital mandate. Unset means zero.
        deployable = portfolio.deployable_capital(self.live_capital_limit)
        qty_by_capital = deployable / price

        # Liquidity participation cap.
        qty_by_liquidity = qty_by_concentration
        if avg_dollar_volume is not None and avg_dollar_volume > ZERO:
            max_notional = (
                avg_dollar_volume * self.policy.liquidity.max_pct_of_avg_dollar_volume
            )
            qty_by_liquidity = max_notional / price

        # Book depth cap.
        qty_by_depth = qty_by_concentration
        if book is not None:
            depth = book.depth_within("buy", self.policy.liquidity.depth_band_pct)
            if depth > ZERO:
                qty_by_depth = depth

        quantity = min(
            qty_by_risk,
            qty_by_concentration,
            qty_by_strategy,
            qty_by_capital,
            qty_by_liquidity,
            qty_by_depth,
        )

        # Regime may only shrink.
        quantity *= regime.exposure_multiplier

        if quantity <= ZERO:
            return self._reject(
                [
                    "sizing produced zero shares (binding constraint: "
                    f"capital={qty_by_capital:.4f}, risk={qty_by_risk:.4f}, "
                    f"regime multiplier={regime.exposure_multiplier})"
                ],
                consulted,
            )

        notional = quantity * price
        if notional < self.policy.per_trade.min_position_notional_usd:
            return self._reject(
                [
                    f"position notional {notional:.2f} below minimum "
                    f"{self.policy.per_trade.min_position_notional_usd}; too "
                    "small to overcome costs"
                ],
                consulted,
            )

        # --- 14. Whole-share requirement when a stop is needed -------------
        consulted.append("fractional_stop_constraint")
        is_fractional = quantity != quantity.to_integral_value()
        if is_fractional and self.policy.broker.require_whole_shares_when_stop_required:
            whole = quantity.to_integral_value(rounding="ROUND_DOWN")
            if whole <= ZERO:
                return self._reject(
                    [
                        f"{signal.symbol} at {price} requires a fractional "
                        "position, but a fractional position cannot carry a "
                        "broker-side protective stop"
                    ],
                    consulted,
                )
            quantity = whole
            notional = quantity * price
            reasons.append(
                "rounded down to whole shares so the position can carry a "
                "broker-side stop"
            )

        # --- 15. Portfolio-level limits ------------------------------------
        consulted.append("portfolio_limits")
        open_positions = len([p for p in portfolio.positions if p.quantity != ZERO])
        if open_positions >= self.policy.portfolio.max_open_positions:
            return self._reject(
                [
                    f"already at max open positions "
                    f"({open_positions}/{self.policy.portfolio.max_open_positions})"
                ],
                consulted,
            )

        projected_gross = portfolio.gross_exposure + notional
        if account_value > ZERO:
            projected_gross_pct = projected_gross / account_value
            if projected_gross_pct > self.policy.portfolio.max_gross_exposure_pct:
                return self._reject(
                    [
                        f"projected gross exposure {projected_gross_pct:.1%} "
                        f"exceeds limit "
                        f"{self.policy.portfolio.max_gross_exposure_pct:.1%}"
                    ],
                    consulted,
                )
            # Net exposure. In a long-only book net equals gross, so this is
            # currently the same arithmetic reached a second way -- and it is
            # enforced anyway, because the limit exists to bound directional
            # exposure and must not quietly stop applying the day the account
            # gains the ability to hold anything short. A redundant check costs
            # nothing; a limit that silently lapses costs the position.
            projected_net = portfolio.net_exposure + notional
            projected_net_pct = projected_net / account_value
            if projected_net_pct > self.policy.portfolio.max_net_exposure_pct:
                return self._reject(
                    [
                        f"projected net exposure {projected_net_pct:.1%} exceeds "
                        f"limit {self.policy.portfolio.max_net_exposure_pct:.1%}"
                    ],
                    consulted,
                )

            # Correlation cluster. The concentration `max_sector_pct`
            # cannot see: five positions can sit in five different sectors and
            # still be one bet. On the shipped map AMD, AMDG, AMDL, AMDY and
            # AMUU are a single cluster -- one company and four leveraged
            # products on it -- which a sector limit reads as five Technology
            # names and a diversified book.
            cluster = cluster_exposure(
                portfolio, account_value, signal.symbol, notional
            )
            if cluster.pct > self.policy.portfolio.max_correlation_cluster_pct:
                reason = (
                    f"projected exposure to correlated names {cluster.pct:.1%} "
                    f"exceeds limit "
                    f"{self.policy.portfolio.max_correlation_cluster_pct:.1%}"
                )
                # Named, because "cluster 1423 would reach 47%" tells an
                # operator nothing and "AMD and AMDL already held" tells them
                # everything.
                if cluster.peers_held:
                    reason += (
                        "; already holding "
                        + ", ".join(cluster.peers_held[:5])
                        + (" and others" if len(cluster.peers_held) > 5 else "")
                        + f", which move with {signal.symbol} at correlation "
                        f">= {self.policy.portfolio.correlation_cluster_threshold}"
                    )
                return self._reject([reason], consulted)

            # Portfolio beta. Of every unenforced field in this file, the
            # one most directly tied to what the system is for: the objective
            # is net factor alpha, and a book that is simply long 1.6 beta into
            # a rising market has produced none. Without this the portfolio
            # could carry any market exposure it liked and still report a
            # return, with nothing to distinguish that from skill.
            projected_beta = portfolio_beta(
                portfolio,
                account_value,
                additional=(signal.symbol, notional),
            )
            if projected_beta.beta > self.policy.portfolio.max_portfolio_beta:
                reason = (
                    f"projected portfolio beta {projected_beta.beta:.2f} exceeds "
                    f"limit {self.policy.portfolio.max_portfolio_beta:.2f}"
                )
                # Named, not buried. A refusal resting on assumed betas should
                # say so, so the audit trail distinguishes a measured breach
                # from an assumed one.
                if projected_beta.rests_on_assumptions:
                    reason += (
                        "; beta assumed 1.0 for "
                        + ", ".join(projected_beta.assumed_symbols[:5])
                        + (
                            " and others"
                            if len(projected_beta.assumed_symbols) > 5
                            else ""
                        )
                    )
                return self._reject([reason], consulted)

            projected_cash = portfolio.cash - notional
            if projected_cash / account_value < self.policy.portfolio.min_cash_pct:
                return self._reject(
                    [
                        f"trade would leave cash below the "
                        f"{self.policy.portfolio.min_cash_pct:.1%} floor"
                    ],
                    consulted,
                )

            # Sector concentration. This limit has existed in risk_policy.yaml
            # since the first commit and was never enforced, because nothing
            # knew what sector anything was in -- Tiingo does not entitle sector
            # membership on this plan. SEC SIC codes now supply it.
            #
            # An UNKNOWN sector is treated as its own bucket rather than
            # ignored. Skipping unclassified names would let a book concentrate
            # entirely in things the classifier could not identify, which is
            # precisely the population most likely to be unusual.
            #
            # Funds are resolved separately, because SIC describes what a
            # company does and a fund does not do anything -- it holds things
            # that do. Running the limit against the real book found XLE and
            # XLV, the Energy and Health Care Select SPDRs, both classified
            # UNKNOWN: a concentration limit blind to sector funds is blind to
            # the most explicit sector exposure it is possible to hold.
            #
            # A DIVERSIFIED fund is exempt rather than bucketed. VOO was 34.7%
            # of that same book and counted toward UNKNOWN, breaching the limit
            # for a concentration that does not exist -- a broad-market fund is
            # the market, not a sector bet. An operator who watches a limit fire
            # for a bad reason learns to ignore it.
            consulted.append("max_sector_pct")
            sector = self.sector_of(signal.symbol, signal_sector)
            # DIVERSIFIED skips this one check and nothing else: the limit does
            # not apply, but every later limit still does.
            if sector != DIVERSIFIED:
                by_sector = self._exposure_by_sector(portfolio)
                projected_sector = by_sector.get(sector, ZERO) + notional
                projected_sector_pct = projected_sector / account_value
                if projected_sector_pct > self.policy.portfolio.max_sector_pct:
                    return self._reject(
                        [
                            f"projected {sector} exposure "
                            f"{projected_sector_pct:.1%} exceeds the "
                            f"{self.policy.portfolio.max_sector_pct:.1%} sector limit"
                        ],
                        consulted,
                    )

            # Industry, one level finer than sector. `max_industry_pct`
            # is the last of the concentration limits that enforced nothing.
            # Five pharmaceutical names are one bet on drug pricing and one
            # FDA calendar; the sector limit calls them 14% of a Healthcare
            # bucket that also holds hospitals and device makers.
            consulted.append("max_industry_pct")
            industry = self.industry_of(signal.symbol)
            if industry != UNKNOWN_GROUP:
                by_industry = self._exposure_by_industry(portfolio)
                projected_industry = by_industry.get(industry, ZERO) + notional
                projected_industry_pct = projected_industry / account_value
                if projected_industry_pct > self.policy.portfolio.max_industry_pct:
                    return self._reject(
                        [
                            f"projected {industry} exposure "
                            f"{projected_industry_pct:.1%} exceeds the "
                            f"{self.policy.portfolio.max_industry_pct:.1%} "
                            "industry limit"
                        ],
                        consulted,
                    )

        # Leveraged ETF budget.
        if self.is_leveraged(signal.symbol):
            consulted.append("leveraged_etf_limit")
            existing_lev = sum(
                (
                    p.market_value or ZERO
                    for p in portfolio.positions
                    if self.is_leveraged(p.symbol)
                ),
                ZERO,
            )
            projected_lev_pct = (existing_lev + notional) / account_value
            if projected_lev_pct > self.policy.portfolio.max_leveraged_etf_pct:
                return self._reject(
                    [
                        f"leveraged/inverse ETF exposure {projected_lev_pct:.1%} "
                        f"exceeds limit "
                        f"{self.policy.portfolio.max_leveraged_etf_pct:.1%}; these "
                        "instruments reset daily and decay on path"
                    ],
                    consulted,
                )

        # --- 16. Pattern Day Trader ----------------------------------------
        consulted.append("pdt")
        if (
            self.policy.broker.pdt_enabled
            and account_value < self.policy.broker.pdt_equity_threshold_usd
            and day_trades_used >= self.policy.broker.max_day_trades_per_5_business_days
        ):
            return self._reject(
                [
                    f"pattern day trader limit reached "
                    f"({day_trades_used}/"
                    f"{self.policy.broker.max_day_trades_per_5_business_days} "
                    f"day trades in 5 business days, account below "
                    f"${self.policy.broker.pdt_equity_threshold_usd})"
                ],
                consulted,
            )

        # --- approved -------------------------------------------------------
        resized = quantity < qty_by_risk or bool(reasons)
        return RiskDecision(
            verdict=RiskVerdict.RESIZED if resized else RiskVerdict.APPROVED,
            reasons=tuple(reasons),
            approved_quantity=quantity,
            approved_notional=notional,
            limits_consulted=tuple(consulted),
        )

    # -- exits -------------------------------------------------------------

    def evaluate_exit(
        self,
        signal: TradeSignal,
        portfolio: PortfolioState,
        *,
        now: dt.datetime | None = None,
    ) -> RiskDecision:
        """Exits are permitted under conditions where entries are not.

        A halted, drawn-down, or unreconciled system still needs to be able to
        reduce risk. The only hard requirement is that the position exists and
        has shares the broker will actually let us sell.
        """
        now = now or utc_now()
        consulted = ["exit_path"]

        position = portfolio.position(signal.symbol)
        if position is None or position.quantity <= ZERO:
            return self._reject(
                [f"no open position in {signal.symbol} to exit"], consulted
            )

        sellable = position.sellable_quantity
        if sellable <= ZERO:
            return self._reject(
                [
                    f"{signal.symbol}: no sellable shares after broker holds"
                ],
                consulted,
            )

        return RiskDecision(
            verdict=RiskVerdict.APPROVED,
            approved_quantity=sellable,
            limits_consulted=tuple(consulted),
        )
