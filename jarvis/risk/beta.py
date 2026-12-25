"""Portfolio beta, for the limit that gives the mandate its teeth.

`max_portfolio_beta: 1.30` has been in risk_policy.yaml since the first commit
with nothing reading it. Of every unenforced field found in this pass it is the
one most directly tied to what this system is for: the objective is net factor
alpha, and a book that is simply long 1.6 beta into a rising market has
produced none. Without this check the portfolio could carry any market exposure
it liked and still report a return, and nothing would distinguish that from
skill.

Betas come from `scripts/build_beta_map.py` -- total-return daily returns
against SPY over 252 sessions, Blume-shrunk toward 1.0 -- and are read from
disk, never computed on the decision path. A risk limit that needed a
regression to know whether it was breached would fail whenever the data did.

**An unknown beta is treated as 1.0, and the assumption is reported.** That is
not a way of passing the check quietly. 1.0 is the prior the stored betas are
already shrunk toward, so it is the coherent default rather than a convenient
one; and refusing every symbol without a stored beta would turn a data gap into
a blanket refusal. The names it is applied to are named in the decision reason,
so a book resting on assumed betas says so in its own audit trail.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from jarvis.core.portfolio import PortfolioState
from jarvis.paths import reference

DEFAULT_BETA_PATH = reference("betas.json")

# The prior the stored estimates are shrunk toward, and the assumption applied
# to a symbol with no estimate at all.
ASSUMED_BETA = Decimal("1.0")

ZERO = Decimal("0")


@dataclass(frozen=True)
class BetaEstimate:
    beta: Decimal
    beta_raw: Decimal
    stderr: Decimal
    r2: Decimal
    n: int

    @property
    def is_weakly_identified(self) -> bool:
        """Whether market moves explain little of this symbol's return.

        Roughly a third of the liquid universe sits below an R-squared of 0.05,
        where beta is estimated but barely identified. Those estimates are not
        discarded -- the shrinkage already pulls them toward 1.0, which is the
        right behaviour for a weak signal -- but the property exists so a
        caller can tell a measured 1.4 from a noisy one.
        """
        return self.r2 < Decimal("0.05")


class BetaStore:
    """Cached symbol betas, read off the decision path."""

    def __init__(
        self, estimates: dict[str, BetaEstimate] | None = None, *, as_of: str = ""
    ) -> None:
        self._map = {k.strip().upper(): v for k, v in (estimates or {}).items()}
        self.as_of = as_of

    def __len__(self) -> int:
        return len(self._map)

    def get(self, symbol: str) -> BetaEstimate | None:
        return self._map.get(symbol.strip().upper())

    def beta_for(self, symbol: str) -> tuple[Decimal, bool]:
        """`(beta, is_assumed)`. Never raises, never refuses."""
        found = self.get(symbol)
        if found is None:
            return ASSUMED_BETA, True
        return found.beta, False

    @classmethod
    def load(cls, path: Path | str = DEFAULT_BETA_PATH) -> BetaStore:
        """Load estimates, or an empty store if there are none.

        A missing or unreadable file yields an empty store rather than an
        error. Everything then resolves to the assumed 1.0, which is the
        behaviour the limit had before this module existed, and the assumption
        is still reported.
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

        rows = raw.get("betas")
        if not isinstance(rows, dict):
            return cls()

        out: dict[str, BetaEstimate] = {}
        for symbol, value in rows.items():
            if not isinstance(value, dict) or "beta" not in value:
                continue
            try:
                out[str(symbol)] = BetaEstimate(
                    beta=Decimal(str(value["beta"])),
                    beta_raw=Decimal(str(value.get("beta_raw", value["beta"]))),
                    stderr=Decimal(str(value.get("stderr", 0))),
                    r2=Decimal(str(value.get("r2", 0))),
                    n=int(value.get("n", 0)),
                )
            except (ValueError, ArithmeticError):
                continue
        return cls(out, as_of=str(raw.get("as_of", "")))


_CACHE: BetaStore | None = None


def beta_store(*, reload: bool = False) -> BetaStore:
    global _CACHE
    if _CACHE is None or reload:
        _CACHE = BetaStore.load()
    return _CACHE


@dataclass(frozen=True)
class PortfolioBeta:
    beta: Decimal
    assumed_symbols: tuple[str, ...]

    @property
    def rests_on_assumptions(self) -> bool:
        return bool(self.assumed_symbols)


def portfolio_beta(
    portfolio: PortfolioState,
    account_value: Decimal,
    *,
    store: BetaStore | None = None,
    additional: tuple[str, Decimal] | None = None,
) -> PortfolioBeta:
    """Market beta of the book, optionally including a proposed new position.

    Weights are market value over account value, so cash carries beta zero and
    dilutes the total -- which is the correct treatment and the reason a
    half-invested book of high-beta names can still pass.

    `additional` is `(symbol, notional)` for a position not yet held.
    """
    # `is None`, not `or`: BetaStore defines __len__, so an empty store is
    # falsy and `or` would silently substitute the global one.
    store = beta_store() if store is None else store
    if account_value <= ZERO:
        return PortfolioBeta(ZERO, ())

    weighted = ZERO
    assumed: list[str] = []

    for position in portfolio.positions:
        market_value = position.market_value or ZERO
        if market_value == ZERO:
            continue
        beta, is_assumed = store.beta_for(position.symbol)
        if is_assumed:
            assumed.append(position.symbol.upper())
        weighted += market_value * beta

    if additional is not None:
        symbol, notional = additional
        if notional != ZERO:
            beta, is_assumed = store.beta_for(symbol)
            if is_assumed:
                assumed.append(symbol.upper())
            weighted += notional * beta

    return PortfolioBeta(weighted / account_value, tuple(dict.fromkeys(assumed)))
