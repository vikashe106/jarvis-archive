"""PAPER mode can reach a verified Webull paper account and nothing else.

The guarantees under test, each of which would let a paper run touch real money
if it broke:

  - the paper broker refuses keys that can see ANY non-paper account;
  - PAPER mode refuses any submitter that is not a verified WebullPaperBroker,
    including an impostor that sets `is_paper_venue = True` on itself;
  - PAPER waives only the "not APPROVED_LIVE" blocker -- a risk refusal still
    refuses;
  - SHADOW still sends nothing.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from jarvis.core.enums import OrderSide, OrderType, SignalDirection
from jarvis.core.orders import OrderIntent
from jarvis.core.pipeline import PipelineStage
from jarvis.core.signals import TradeProposal, TradeSignal
from jarvis.execution.engine import (
    ExecutionEngine,
    ExecutionMode,
    PipelineOutcome,
    SubmissionRefused,
)
from jarvis.providers.broker.webull_paper import (
    PaperAccountRefused,
    WebullPaperBroker,
    is_paper_account,
)

PAPER = {"account_id": "P1", "account_class": "PAPER_MARGIN",
         "account_type": "MARGIN", "account_label": "Paper Trading"}
REAL = {"account_id": "R1", "account_class": "INDIVIDUAL_CASH",
        "account_type": "CASH", "account_label": "Individual Cash"}


class _Response:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status

    def json(self):
        return self._body


class _Accounts:
    def __init__(self, accounts):
        self._accounts = accounts

    def get_account_list(self):
        return _Response(self._accounts)


class _Orders:
    def __init__(self):
        self.placed: list[tuple[str, list]] = []

    def place_order(self, account_id, new_orders, client_combo_order_id=None):
        self.placed.append((account_id, new_orders))
        return _Response({"client_order_id": new_orders[0]["client_order_id"]})


class FakeTradeClient:
    def __init__(self, accounts):
        self.account_v2 = _Accounts(accounts)
        self.order_v3 = _Orders()


def _run(coro):
    """Step the coroutine directly: `asyncio.run` opens a socket pair on
    Windows, which the suite's socket guard rightly refuses."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("submit awaited real I/O")


def _intent(qty: str = "3") -> OrderIntent:
    return OrderIntent(symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                       quantity=Decimal(qty), limit_price=Decimal("100.00"))


def _ready_outcome(blockers: list[str] | None = None) -> PipelineOutcome:
    signal = TradeSignal(strategy_id="s", strategy_version="1", symbol="AAPL",
                         direction=SignalDirection.EXIT)
    proposal = TradeProposal(signal=signal)
    outcome = PipelineOutcome(proposal=proposal, ledger=proposal.ledger)
    for stage in PipelineStage:
        if stage is PipelineStage.ORDER_SUBMISSION:
            break
        outcome.ledger.record(stage, True, "ok")
    outcome.final_quantity = Decimal("3")
    outcome.blockers = list(blockers or [])
    return outcome


# -- account identity -------------------------------------------------------


@pytest.mark.parametrize("account", [
    REAL,
    {"account_class": "INDIVIDUAL_CASH", "account_label": "my paper money"},
    {"account_class": "EVENTS_CASH", "account_label": "Events Cash"},
    {"account_class": "SOMETHING_NEW", "account_label": "Unlabelled"},
    {},
])
def test_non_paper_accounts_are_not_paper(account) -> None:
    assert not is_paper_account(account)


def test_marked_paper_account_is_paper() -> None:
    assert is_paper_account(PAPER)


def test_broker_refuses_keys_that_see_a_real_account() -> None:
    with pytest.raises(PaperAccountRefused, match="not marked as paper"):
        WebullPaperBroker(FakeTradeClient([PAPER, REAL]))


def test_broker_refuses_only_real_accounts() -> None:
    with pytest.raises(PaperAccountRefused):
        WebullPaperBroker(FakeTradeClient([REAL]))


def test_broker_refuses_no_accounts_and_ambiguous_paper() -> None:
    with pytest.raises(PaperAccountRefused):
        WebullPaperBroker(FakeTradeClient([]))
    with pytest.raises(PaperAccountRefused, match="exactly one"):
        WebullPaperBroker(FakeTradeClient([PAPER, {**PAPER, "account_id": "P2"}]))


def test_broker_refuses_the_market_data_key_pair() -> None:
    with pytest.raises(PaperAccountRefused, match="same as WEBULL_APP_KEY"):
        WebullPaperBroker(FakeTradeClient([PAPER]), market_data_key="k", paper_key="k")


def test_from_settings_never_falls_back_to_real_keys() -> None:
    from pydantic import SecretStr

    from jarvis.config import Settings

    settings = Settings(_env_file=None, webull_app_key=SecretStr("real"),
                        webull_app_secret=SecretStr("real"))
    with pytest.raises(PaperAccountRefused, match="not set"):
        WebullPaperBroker.from_settings(settings)


def test_order_payload_is_whole_share_limit_only() -> None:
    with pytest.raises(ValueError):
        WebullPaperBroker.order_payload(OrderIntent(
            symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("1")))
    with pytest.raises(ValueError):
        WebullPaperBroker.order_payload(OrderIntent(
            symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("1.5")))
    payload = WebullPaperBroker.order_payload(_intent())
    assert payload["order_type"] == "LIMIT" and payload["quantity"] == "3"
    assert len(payload["client_order_id"]) <= 32


# -- the engine -------------------------------------------------------------


def test_paper_mode_sends_to_a_verified_paper_broker() -> None:
    client = FakeTradeClient([PAPER])
    broker = WebullPaperBroker(client)
    engine = ExecutionEngine(ExecutionMode.PAPER)
    _run(engine.submit(_ready_outcome(), _intent(), broker.send))
    assert len(client.order_v3.placed) == 1
    assert client.order_v3.placed[0][0] == "P1"


def test_paper_mode_refuses_a_plain_callable() -> None:
    sent: list = []

    async def submitter(intent):
        sent.append(intent)

    with pytest.raises(SubmissionRefused, match="verified WebullPaperBroker"):
        _run(ExecutionEngine(ExecutionMode.PAPER).submit(_ready_outcome(), _intent(), submitter))
    assert sent == []


def test_paper_mode_refuses_an_impostor_claiming_to_be_paper() -> None:
    class Impostor:
        is_paper_venue = True

        def __init__(self):
            self.sent = []

        async def send(self, intent):
            self.sent.append(intent)

    impostor = Impostor()
    with pytest.raises(SubmissionRefused):
        _run(ExecutionEngine(ExecutionMode.PAPER).submit(_ready_outcome(), _intent(), impostor.send))
    assert impostor.sent == []


def test_paper_mode_waives_only_the_approval_blocker() -> None:
    client = FakeTradeClient([PAPER])
    broker = WebullPaperBroker(client)
    engine = ExecutionEngine(ExecutionMode.PAPER)

    waivable = _ready_outcome(["strategy is shadow, not APPROVED_LIVE"])
    _run(engine.submit(waivable, _intent(), broker.send))
    assert len(client.order_v3.placed) == 1

    for blocker in ("risk manager did not approve", "a circuit breaker is active",
                    "data freshness check failed", "broker pre-trade review failed"):
        with pytest.raises(SubmissionRefused, match="blocked"):
            _run(engine.submit(_ready_outcome([blocker]), _intent(), broker.send))
    assert len(client.order_v3.placed) == 1


def test_paper_mode_still_enforces_the_approved_quantity() -> None:
    broker = WebullPaperBroker(FakeTradeClient([PAPER]))
    with pytest.raises(SubmissionRefused, match="exceeds approved"):
        _run(ExecutionEngine(ExecutionMode.PAPER).submit(_ready_outcome(), _intent("4"), broker.send))


def test_shadow_mode_sends_nothing_even_to_a_paper_broker() -> None:
    client = FakeTradeClient([PAPER])
    broker = WebullPaperBroker(client)
    with pytest.raises(SubmissionRefused, match="shadow"):
        _run(ExecutionEngine(ExecutionMode.SHADOW).submit(_ready_outcome(), _intent(), broker.send))
    assert client.order_v3.placed == []


# -- sandbox host -----------------------------------------------------------

SANDBOX = "api.sandbox.webull.com"
SANDBOX_ACCOUNTS = [
    {"account_id": "S1", "account_class": "INDIVIDUAL_CASH", "account_label": "Individual Cash"},
    {"account_id": "S2", "account_class": "INDIVIDUAL_MARGIN", "account_label": "Individual Margin"},
    {"account_id": "S3", "account_class": "EVENTS_CASH", "account_label": "Events Cash"},
]


@pytest.mark.parametrize("host,expected", [
    ("api.sandbox.webull.com", True),
    ("https://api.sandbox.webull.com/", True),
    ("api.webull.com", False),
    ("", False),
    (None, False),
    ("sandbox.evil.example.com", False),
    ("api.webull.com.sandbox.example.com", False),
])
def test_sandbox_host_detection(host, expected) -> None:
    from jarvis.providers.broker.webull_paper import is_sandbox_host

    assert is_sandbox_host(host) is expected


def test_sandbox_host_trades_exactly_the_nominated_account() -> None:
    broker = WebullPaperBroker(FakeTradeClient(SANDBOX_ACCOUNTS), host=SANDBOX)
    assert broker.account_id == "S1" and broker.is_paper_venue


def test_sandbox_refuses_when_the_nominated_class_is_absent_or_ambiguous() -> None:
    with pytest.raises(PaperAccountRefused, match="exactly one"):
        WebullPaperBroker(FakeTradeClient(SANDBOX_ACCOUNTS), host=SANDBOX,
                          account_class="IRA")
    twice = [*SANDBOX_ACCOUNTS, {**SANDBOX_ACCOUNTS[0], "account_id": "S9"}]
    with pytest.raises(PaperAccountRefused, match="exactly one"):
        WebullPaperBroker(FakeTradeClient(twice), host=SANDBOX)


def test_the_same_accounts_on_production_are_refused() -> None:
    with pytest.raises(PaperAccountRefused, match="not marked as paper"):
        WebullPaperBroker(FakeTradeClient(SANDBOX_ACCOUNTS), host="api.webull.com")


def test_sandbox_still_refuses_the_market_data_key_pair() -> None:
    with pytest.raises(PaperAccountRefused, match="same as WEBULL_APP_KEY"):
        WebullPaperBroker(FakeTradeClient(SANDBOX_ACCOUNTS), host=SANDBOX,
                          market_data_key="k", paper_key="k")


# -- the assurance waiver -----------------------------------------------------


NO_RECORD = ("statistical", "CRITICAL",
             "strategy has no validation record; absence of evidence is not evidence")
NOT_APPROVED = ("risk", "CRITICAL", "strategy not approved for live")


def _reviewed_outcome(findings, disposition=None, risk_qty="3"):
    from jarvis.core.enums import RiskVerdict
    from jarvis.core.signals import RiskDecision
    from jarvis.decision.assurance import DecisionReview, Disposition, Severity

    outcome = _ready_outcome([
        "strategy is SHADOW, not APPROVED_LIVE",
        "assurance reduced the size to zero",
        "decision assurance returned BLOCK",
    ])
    review = DecisionReview(proposal_id="p", primary_strategy="s", strategy_version="1")
    for finding in findings:
        category, severity = finding[0], finding[1]
        message = finding[2] if len(finding) > 2 else "x"
        review.add(category, getattr(Severity, severity), message)
    review.disposition = disposition or Disposition.BLOCK
    outcome.review = review
    outcome.final_quantity = Decimal("0")  # what apply_to does on a BLOCK
    outcome.risk_decision = RiskDecision(verdict=RiskVerdict.APPROVED,
                                         approved_quantity=Decimal(risk_qty))
    return outcome


def test_paper_waives_a_block_whose_only_objection_is_validation() -> None:
    client = FakeTradeClient(SANDBOX_ACCOUNTS)
    broker = WebullPaperBroker(client, host=SANDBOX)
    outcome = _reviewed_outcome([NO_RECORD, NOT_APPROVED])
    _run(ExecutionEngine(ExecutionMode.PAPER).submit(outcome, _intent("3"), broker.send))
    assert len(client.order_v3.placed) == 1


def test_waived_size_never_exceeds_the_risk_managers() -> None:
    broker = WebullPaperBroker(FakeTradeClient(SANDBOX_ACCOUNTS), host=SANDBOX)
    outcome = _reviewed_outcome([NO_RECORD], risk_qty="2")
    with pytest.raises(SubmissionRefused, match="exceeds approved"):
        _run(ExecutionEngine(ExecutionMode.PAPER).submit(outcome, _intent("3"), broker.send))


@pytest.mark.parametrize("findings", [
    [NO_RECORD, ("execution", "CRITICAL", "spread too wide")],
    [NO_RECORD, ("review", "CRITICAL", "reviewer unavailable: no reviewer configured")],
    [("statistical", "CRITICAL", "validation failed")],
    [("statistical", "CRITICAL", "fails deflated Sharpe")],
    [("statistical", "CRITICAL", "likely overfit")],
    [("risk", "CRITICAL", "exceeds sector limit")],
    [("freshness", "CRITICAL", "stale")],
    [],
])
def test_paper_still_refuses_any_other_critical_finding(findings) -> None:
    client = FakeTradeClient(SANDBOX_ACCOUNTS)
    broker = WebullPaperBroker(client, host=SANDBOX)
    with pytest.raises(SubmissionRefused):
        _run(ExecutionEngine(ExecutionMode.PAPER).submit(
            _reviewed_outcome(findings), _intent("3"), broker.send))
    assert client.order_v3.placed == []


def test_paper_never_waives_human_review() -> None:
    from jarvis.decision.assurance import Disposition

    client = FakeTradeClient(SANDBOX_ACCOUNTS)
    broker = WebullPaperBroker(client, host=SANDBOX)
    outcome = _reviewed_outcome([NO_RECORD], Disposition.HUMAN_REVIEW)
    with pytest.raises(SubmissionRefused):
        _run(ExecutionEngine(ExecutionMode.PAPER).submit(outcome, _intent("3"), broker.send))
    assert client.order_v3.placed == []


def test_live_mode_gets_no_assurance_waiver() -> None:
    sent: list = []

    async def submitter(intent):
        sent.append(intent)

    with pytest.raises(SubmissionRefused, match="blocked"):
        _run(ExecutionEngine(ExecutionMode.LIVE).submit(
            _reviewed_outcome([NO_RECORD]), _intent("3"), submitter))
    assert sent == []
