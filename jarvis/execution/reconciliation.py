"""Broker reconciliation.

Before any decision is made, JARVIS must be able to prove it knows what it
holds. This module is that proof, and its output is the only thing that may set
`PortfolioState.reconciled = True` -- which the RiskManager requires before it
will approve a single entry.

The failure this defends against is not the broker being wrong. It is JARVIS
being confidently wrong: acting on a portfolio snapshot that is stale, that
disagrees with itself arithmetically, or that omits a position someone opened in
the app five minutes ago. Every one of those produces a plausible-looking order
for the wrong size, in the wrong name, or on top of exposure that already exists.

Reconciliation deliberately reports rather than repairs. When state cannot be
trusted the correct action is to stop, not to guess which of two disagreeing
numbers is right.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal

from jarvis.core.clock import utc_now
from jarvis.core.enums import CircuitBreakerReason, OrderType
from jarvis.core.orders import BrokerOrder
from jarvis.core.portfolio import PortfolioState
from jarvis.providers.broker.adapter import BrokerAdapterError, RobinhoodBroker
from jarvis.risk.breakers import RiskState

ZERO = Decimal("0")

# The broker reports total, equity, cash and crypto independently. They should
# add up; a gap beyond this means one of them is stale mid-update and neither
# can be trusted for sizing.
BALANCE_TOLERANCE = Decimal("0.02")


@dataclass
class ReconciliationReport:
    """What reconciliation found. Truthy `ok` is required to trade."""

    at: dt.datetime = field(default_factory=utc_now)
    ok: bool = True
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    positions_held: int = 0
    open_orders: int = 0
    jarvis_orders: int = 0
    external_orders: int = 0
    unprotected_positions: list[str] = field(default_factory=list)
    protected_positions: list[str] = field(default_factory=list)
    encumbered_positions: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        self.ok = False
        self.failures.append(reason)

    def warn(self, reason: str) -> None:
        self.warnings.append(reason)

    def render(self) -> str:
        lines = [
            f"Reconciliation {'PASSED' if self.ok else 'FAILED'} "
            f"at {self.at.isoformat(timespec='seconds')}",
            f"  positions       {self.positions_held}",
            f"  open orders     {self.open_orders} "
            f"(jarvis {self.jarvis_orders}, external {self.external_orders})",
        ]
        if self.protected_positions:
            lines.append(f"  protected       {', '.join(self.protected_positions)}")
        if self.unprotected_positions:
            lines.append(
                f"  NO STOP         {', '.join(self.unprotected_positions)}"
            )
        if self.encumbered_positions:
            lines.append(
                f"  held for sells  {', '.join(self.encumbered_positions)}"
            )
        for failure in self.failures:
            lines.append(f"  FAIL  {failure}")
        for warning in self.warnings:
            lines.append(f"  warn  {warning}")
        return "\n".join(lines)


class Reconciler:
    """Verifies broker state and decides whether it may be traded on."""

    def __init__(
        self,
        broker: RobinhoodBroker,
        risk_state: RiskState | None = None,
        *,
        balance_tolerance: Decimal = BALANCE_TOLERANCE,
    ) -> None:
        self.broker = broker
        self.risk_state = risk_state
        self.balance_tolerance = balance_tolerance

    def reconcile(self) -> tuple[PortfolioState, ReconciliationReport]:
        """Read the broker, check it against itself, and mark it trustworthy or not.

        Returns the portfolio either way. A caller that ignores the report and
        uses the state anyway still cannot trade on it, because `reconciled`
        stays False and the RiskManager rejects unreconciled state.
        """
        report = ReconciliationReport()

        # 1. The account must be one JARVIS is permitted to act on.
        try:
            self.broker.verify_account_is_agentic()
        except BrokerAdapterError as exc:
            report.fail(str(exc))
            return self._unreconciled(report)

        # 2. Read portfolio and positions.
        try:
            portfolio = self.broker.get_portfolio()
        except Exception as exc:
            report.fail(f"could not read portfolio: {type(exc).__name__}")
            return self._unreconciled(report)

        report.positions_held = len(portfolio.positions)

        # 3. Read open orders.
        try:
            orders = self.broker.get_open_orders()
        except Exception as exc:
            report.fail(f"could not read open orders: {type(exc).__name__}")
            return self._unreconciled(report, portfolio)

        report.open_orders = len(orders)
        report.jarvis_orders = sum(1 for o in orders if o.placed_by_jarvis)
        report.external_orders = report.open_orders - report.jarvis_orders

        # 4. Balances must agree with themselves.
        self._check_balances(portfolio, report)

        # 5. Positions must be internally coherent.
        self._check_positions(portfolio, report)

        # 6. Protective-stop coverage.
        self._check_protection(portfolio, orders, report)

        # 7. Orders JARVIS did not place are observed, never assumed.
        if report.external_orders:
            report.warn(
                f"{report.external_orders} open order(s) were not placed by JARVIS; "
                "they are monitored but will never be cancelled or modified"
            )

        if not report.ok:
            self._trip(report)
            return self._unreconciled(report, portfolio)

        return portfolio.model_copy(update={"reconciled": True}), report

    # -- checks ------------------------------------------------------------

    def _check_balances(
        self, portfolio: PortfolioState, report: ReconciliationReport
    ) -> None:
        if portfolio.total_value <= ZERO:
            report.fail("broker reports zero or negative account value")
            return

        components = (
            portfolio.equity_value
            + portfolio.cash
            + portfolio.crypto_value
            + portfolio.options_value
        )
        gap = abs(portfolio.total_value - components)
        # Compare proportionally; a fixed cent tolerance is meaningless across
        # account sizes.
        if portfolio.total_value > ZERO:
            relative = gap / portfolio.total_value
            if relative > self.balance_tolerance:
                report.fail(
                    f"balances disagree: total {portfolio.total_value} vs "
                    f"components {components} (off by {relative:.2%}); one of "
                    "them is stale and neither can size an order"
                )

        if portfolio.buying_power < ZERO:
            report.fail(f"negative buying power reported ({portfolio.buying_power})")

    def _check_positions(
        self, portfolio: PortfolioState, report: ReconciliationReport
    ) -> None:
        for position in portfolio.positions:
            if position.quantity < ZERO:
                # Agentic accounts cannot short, so this is a data problem.
                report.fail(
                    f"{position.symbol}: negative quantity {position.quantity} on an "
                    "account that cannot short"
                )
            held = (
                position.shares_held_for_sells
                + position.shares_held_for_grants
                + position.shares_held_for_options
                + position.shares_held_for_transfer
            )
            if held > position.quantity:
                report.fail(
                    f"{position.symbol}: {held} shares encumbered but only "
                    f"{position.quantity} held"
                )
            if position.shares_held_for_sells > ZERO:
                report.encumbered_positions.append(
                    f"{position.symbol}({position.shares_held_for_sells})"
                )
            if position.average_buy_price is None:
                report.warn(
                    f"{position.symbol}: no average cost reported; position may "
                    "still be settling"
                )

    def _check_protection(
        self,
        portfolio: PortfolioState,
        orders: tuple[BrokerOrder, ...],
        report: ReconciliationReport,
    ) -> None:
        """Record which positions have a resting stop and which do not.

        Not a failure. A position without a stop is a fact about the portfolio's
        risk, and the operator needs to see it -- especially since stops do not
        run outside regular hours at this broker, so overnight exposure is
        unprotected regardless of what is resting.
        """
        stops = {
            order.symbol
            for order in orders
            if order.order_type in {OrderType.STOP_MARKET, OrderType.STOP_LIMIT}
        }
        for position in portfolio.positions:
            if position.quantity <= ZERO:
                continue
            if position.symbol in stops:
                report.protected_positions.append(position.symbol)
            else:
                report.unprotected_positions.append(position.symbol)

        if report.unprotected_positions:
            report.warn(
                f"{len(report.unprotected_positions)} position(s) have no resting "
                "protective stop"
            )

    # -- outcomes ----------------------------------------------------------

    def _trip(self, report: ReconciliationReport) -> None:
        if self.risk_state is None:
            return
        self.risk_state.trip(
            CircuitBreakerReason.RECONCILIATION_FAILED,
            "; ".join(report.failures)[:300],
        )

    @staticmethod
    def _unreconciled(
        report: ReconciliationReport, portfolio: PortfolioState | None = None
    ) -> tuple[PortfolioState, ReconciliationReport]:
        report.ok = False
        if portfolio is not None:
            return portfolio.model_copy(update={"reconciled": False}), report
        # No usable state at all. Callers must check `report.ok`, and the
        # RiskManager independently refuses unreconciled portfolios.
        raise BrokerAdapterError(
            "reconciliation could not read broker state: "
            + "; ".join(report.failures)
        )
