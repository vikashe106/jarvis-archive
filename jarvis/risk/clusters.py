"""Correlation clusters: the concentration a sector limit cannot see.

`max_correlation_cluster_pct: 0.40` and `correlation_cluster_threshold: 0.75`
sat in risk_policy.yaml from the first commit with nothing reading either.
Together they answer a question `max_sector_pct` cannot: five positions can sit
in five different sectors and still be one bet.

The clustering makes the point better than an argument. On the shipped map,
`AMD`, `AMDG`, `AMDL`, `AMDY` and `AMUU` are one cluster -- one company and four
leveraged or derivative products on it. A sector limit sees five Technology
names and a diversified book. `AGG`, `BND`, `BNDW`, `BOND` and `CORP` are
another; `IWM`, `IJH`, `IWO` and `IWC` a third.

Assignments are built offline by `scripts/build_correlation_clusters.py` and
read from disk, the same shape as the sector and beta maps. A limit that needed
a 3,618-square correlation matrix at decision time would fail whenever the data
did.

**A symbol with no assignment is treated as its own cluster.** That is the
permissive direction and is chosen deliberately: there is no evidence it moves
with anything, and `max_position_pct` already bounds a single name. Inventing a
link would refuse trades on a correlation nobody measured.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from jarvis.core.portfolio import PortfolioState
from jarvis.paths import reference

DEFAULT_CLUSTER_PATH = reference("correlation_clusters.json")

ZERO = Decimal("0")


class ClusterStore:
    """Symbol to correlation-cluster id."""

    def __init__(
        self,
        clusters: dict[str, int] | None = None,
        *,
        as_of: str = "",
        threshold: float = 0.0,
    ) -> None:
        self._map = {k.strip().upper(): int(v) for k, v in (clusters or {}).items()}
        self.as_of = as_of
        self.threshold = threshold

    def __len__(self) -> int:
        return len(self._map)

    def get(self, symbol: str) -> int | None:
        return self._map.get(symbol.strip().upper())

    def members(self, cluster_id: int) -> tuple[str, ...]:
        return tuple(sorted(s for s, c in self._map.items() if c == cluster_id))

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CLUSTER_PATH) -> ClusterStore:
        """Load assignments, or an empty store if there are none.

        An empty store makes every symbol a singleton, which is the behaviour
        the limit had before this module existed: it can then never refuse, and
        the other concentration limits still apply.
        """
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()

        rows = raw.get("clusters")
        if not isinstance(rows, dict):
            return cls()

        out: dict[str, int] = {}
        for symbol, cluster in rows.items():
            try:
                out[str(symbol)] = int(cluster)
            except (TypeError, ValueError):
                continue
        return cls(
            out,
            as_of=str(raw.get("as_of", "")),
            threshold=float(raw.get("threshold", 0.0) or 0.0),
        )


_CACHE: ClusterStore | None = None


def cluster_store(*, reload: bool = False) -> ClusterStore:
    global _CACHE
    if _CACHE is None or reload:
        _CACHE = ClusterStore.load()
    return _CACHE


@dataclass(frozen=True)
class ClusterExposure:
    """Projected exposure to whatever a candidate symbol moves with."""

    pct: Decimal
    cluster_id: int | None
    peers_held: tuple[str, ...]

    @property
    def is_singleton(self) -> bool:
        """Whether nothing already held moves with the candidate."""
        return not self.peers_held


def cluster_exposure(
    portfolio: PortfolioState,
    account_value: Decimal,
    symbol: str,
    notional: Decimal,
    *,
    store: ClusterStore | None = None,
) -> ClusterExposure:
    """Share of the account that would sit in the candidate's cluster.

    Includes the proposed position. `peers_held` names the positions already
    held that move with it, because "cluster 1423 would reach 47%" tells an
    operator nothing and "AMD and AMDL already held" tells them everything.
    """
    # `is None`, not `or`: ClusterStore defines __len__, so an empty store
    # is falsy and `or` would silently discard a caller's explicit empty
    # store in favour of the global one -- turning a test of the
    # no-data path into a test of the shipped map.
    store = cluster_store() if store is None else store
    if account_value <= ZERO:
        return ClusterExposure(ZERO, None, ())

    cluster_id = store.get(symbol)
    if cluster_id is None:
        # No assignment: its own cluster, so only the proposed notional counts.
        return ClusterExposure(notional / account_value, None, ())

    exposure = notional
    peers: list[str] = []
    for position in portfolio.positions:
        if store.get(position.symbol) != cluster_id:
            continue
        market_value = position.market_value or ZERO
        if market_value == ZERO:
            continue
        exposure += market_value
        peers.append(position.symbol.upper())

    return ClusterExposure(
        exposure / account_value, cluster_id, tuple(sorted(set(peers)))
    )
