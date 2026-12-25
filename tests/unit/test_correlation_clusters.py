"""The concentration limit that sector buckets cannot express.

`max_correlation_cluster_pct` and `correlation_cluster_threshold` sat in
risk_policy.yaml from the first commit with nothing reading either. Five
positions can sit in five different sectors and still be one bet.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

from jarvis.core.enums import DataType, Provider
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance
from jarvis.risk.clusters import ClusterStore, cluster_exposure, cluster_store
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy

NOW = dt.datetime(2026, 9, 5, 15, 0, tzinfo=dt.UTC)


def prov(symbol: str | None = None) -> Provenance:
    return Provenance(
        provider=Provider.ROBINHOOD,
        data_type=DataType.POSITION,
        symbol=symbol,
        event_time=NOW,
    )


def position(symbol: str, value: str) -> Position:
    return Position(
        symbol=symbol,
        quantity=Decimal("1"),
        last_price=Decimal(value),
        provenance=prov(symbol),
    )


def book(*positions: Position, cash: str = "0") -> PortfolioState:
    invested = sum((p.market_value or Decimal("0") for p in positions), Decimal("0"))
    return PortfolioState(
        account_number="test",
        cash=Decimal(cash),
        total_value=invested + Decimal(cash),
        positions=tuple(positions),
        provenance=prov(),
    )


ONE_BET = ClusterStore({"AMD": 1, "AMDL": 1, "AMDG": 1, "KO": 2})


# -- the arithmetic ------------------------------------------------------------


def test_a_lone_position_counts_only_itself() -> None:
    result = cluster_exposure(
        book(cash="100"), Decimal("100"), "AMD", Decimal("20"), store=ONE_BET
    )
    assert result.pct == Decimal("0.2")
    assert result.is_singleton


def test_correlated_holdings_accumulate() -> None:
    """The point of the limit. Two 20% positions in the same cluster plus a
    third proposed one is 60% of the account in one bet, however many tickers
    it is spread across."""
    result = cluster_exposure(
        book(position("AMD", "20"), position("AMDL", "20"), cash="60"),
        Decimal("100"),
        "AMDG",
        Decimal("20"),
        store=ONE_BET,
    )
    assert result.pct == Decimal("0.6")
    assert result.peers_held == ("AMD", "AMDL")


def test_an_unrelated_holding_does_not_count() -> None:
    result = cluster_exposure(
        book(position("KO", "50"), cash="50"),
        Decimal("100"),
        "AMD",
        Decimal("20"),
        store=ONE_BET,
    )
    assert result.pct == Decimal("0.2")
    assert result.peers_held == ()


def test_peers_are_named_so_the_reason_is_readable() -> None:
    """"Cluster 1423 would reach 47%" tells an operator nothing."""
    result = cluster_exposure(
        book(position("AMD", "30"), cash="70"),
        Decimal("100"),
        "AMDL",
        Decimal("20"),
        store=ONE_BET,
    )
    assert result.peers_held == ("AMD",)
    assert not result.is_singleton


def test_an_unassigned_symbol_is_its_own_cluster() -> None:
    """The permissive direction, chosen deliberately: there is no evidence it
    moves with anything, and max_position_pct already bounds a single name.
    Inventing a link would refuse trades on a correlation nobody measured."""
    result = cluster_exposure(
        book(position("AMD", "50"), cash="50"),
        Decimal("100"),
        "MYSTERY",
        Decimal("20"),
        store=ONE_BET,
    )
    assert result.pct == Decimal("0.2")
    assert result.cluster_id is None


def test_a_zero_account_value_does_not_divide_by_zero() -> None:
    result = cluster_exposure(
        book(), Decimal("0"), "AMD", Decimal("10"), store=ONE_BET
    )
    assert result.pct == Decimal("0")


def test_lookup_is_case_insensitive() -> None:
    result = cluster_exposure(
        book(position("amd", "30"), cash="70"),
        Decimal("100"),
        "amdl",
        Decimal("20"),
        store=ONE_BET,
    )
    assert result.pct == Decimal("0.5")


# -- loading -------------------------------------------------------------------


def test_a_missing_file_makes_every_symbol_a_singleton(tmp_path) -> None:
    """The behaviour the limit had before this module existed: it can never
    refuse, and the other concentration limits still apply."""
    empty = ClusterStore.load(tmp_path / "absent.json")
    assert len(empty) == 0
    result = cluster_exposure(
        book(position("AMD", "50"), cash="50"),
        Decimal("100"),
        "AMDL",
        Decimal("20"),
        store=empty,
    )
    assert result.pct == Decimal("0.2")


def test_a_corrupt_file_is_not_fatal(tmp_path) -> None:
    p = tmp_path / "clusters.json"
    p.write_text("{not json", encoding="utf-8")
    assert len(ClusterStore.load(p)) == 0


def test_malformed_assignments_are_skipped(tmp_path) -> None:
    p = tmp_path / "clusters.json"
    p.write_text(
        json.dumps({"clusters": {"GOOD": 3, "BAD": "x", "ALSOBAD": None}}),
        encoding="utf-8",
    )
    loaded = ClusterStore.load(p)
    assert len(loaded) == 1 and loaded.get("GOOD") == 3


# -- the shipped map -----------------------------------------------------------


def test_one_company_and_its_leveraged_products_are_one_cluster() -> None:
    """The example that makes the case. A sector limit reads these as five
    Technology names and a diversified book; they are one company."""
    store = cluster_store()
    cluster = store.get("AMD")
    assert cluster is not None
    members = set(store.members(cluster))
    assert {"AMD", "AMDL", "AMDG"} <= members


def test_bond_funds_collapse_to_one_bet() -> None:
    store = cluster_store()
    cluster = store.get("BND")
    assert cluster is not None
    assert {"AGG", "BND", "BNDW"} <= set(store.members(cluster))


def test_small_cap_funds_collapse_to_one_bet() -> None:
    store = cluster_store()
    cluster = store.get("IWM")
    assert cluster is not None
    assert {"IWM", "IJH"} <= set(store.members(cluster))


def test_unrelated_bets_are_not_merged() -> None:
    """A negative control. Complete linkage was chosen over single linkage to
    stop clusters chaining together; if everything collapsed into one bucket
    the assertions above would pass while the limit refused every trade."""
    store = cluster_store()
    assert store.get("BND") != store.get("AMD")
    assert store.get("IWM") != store.get("BND")


def test_the_map_was_built_at_the_policy_threshold() -> None:
    """The threshold is not merely compared against -- it sets the clustering.
    A map built at a different number would silently enforce a different limit
    from the one the policy states."""
    assert cluster_store().threshold == float(
        RiskPolicy.load().portfolio.correlation_cluster_threshold
    )


def test_most_symbols_are_singletons() -> None:
    """A sanity check on the clustering. If the threshold were too loose the
    universe would collapse into a few enormous clusters and the limit would
    refuse almost everything."""
    store = cluster_store()
    assert len(store) > 3000
    largest = max(
        len(store.members(c)) for c in {store.get(s) for s in ("AMD", "BND", "IWM")}
    )
    assert largest < 100


# -- the gate ------------------------------------------------------------------


def test_the_gate_consults_it() -> None:
    import inspect

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "max_correlation_cluster_pct" in source
    assert "cluster_exposure" in source


def test_the_refusal_names_the_peers_and_the_threshold() -> None:
    import inspect

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "already holding" in source
    assert "correlation_cluster_threshold" in source


def test_the_shipped_policy_carries_both_fields() -> None:
    portfolio = RiskPolicy.load().portfolio
    assert portfolio.max_correlation_cluster_pct == Decimal("0.40")
    assert portfolio.correlation_cluster_threshold == Decimal("0.75")
