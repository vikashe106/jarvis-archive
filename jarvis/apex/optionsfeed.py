"""Live option surfaces for the scorecard's sixth dimension.

`options_risk` has read `-- no data` on every surfaced name since it was
written. Ten underlyings have local option history and the scan ranks 2,258, so
in practice every name is scored on five dimensions and shrunk toward neutral.
This fills it from the broker, which carries chains for the whole listed
universe and costs nothing.

**IV is computed here, not read, even though the broker supplies one.**
`get_option_quotes` returns `implied_volatility` populated for most contracts
(20 of 20 sampled on AAPL, 19 of 20 on NMM). It is still not what gets used.
`greeks.py` states the reason and it is a safety argument rather than a
stylistic one: a vendor's IV is a number with an undocumented model behind it,
and safety invariant 4 requires that anything capable of influencing a position
be deterministic Python. So the mark price goes through the same bisection the
rest of this package uses, and the broker's figure is kept alongside as a
cross-check -- a large disagreement means one of the two models is wrong about
that contract, which is worth seeing rather than averaging away.

**What can be computed today and what cannot.**

  skew, term structure    from a single snapshot -- available immediately
  IV RANK                 needs a trailing distribution of this name's own IV,
                          so it is UNAVAILABLE until history accumulates

That asymmetry is not a limitation to work around; it is the honest state of a
feed that starts today. `iv_rank` returns None until there are enough stored
observations, and `conviction.py` already treats a missing component as missing
rather than substituting a neutral 0.5. Writing a placeholder would launder
absence into evidence, which is the failure mode APEX's second rule exists to
prevent.

**Only the surfaced names.** A chain plus quotes is several calls per symbol,
and nothing below the scan floor is ever read by anybody. The shortlist is
capped at 25.

**Illiquid chains will fail, and that is the correct outcome.** NMM's front
month quotes 36.20 bid against 39.80 ask on a 38.00 mark -- a 9% spread on zero
volume and zero open interest. Bisection on a price that wide either converges
on nonsense or reports the price outside the no-arbitrage bounds. This module
requires open interest and a spread ceiling before trusting a contract, and
returns None rather than a number it cannot stand behind.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jarvis.apex.greeks import (
    implied_volatility,
    iv_rank,
    skew_25_delta,
    term_structure_slope,
)

__all__ = [
    "ENRICH_TOP_N",
    "IV_HISTORY_PATH",
    "MIN_OBSERVATIONS_FOR_RANK",
    "OptionSurface",
    "enrich",
    "load_iv_history",
    "rank_for",
    "record_surface",
    "surface_for",
]

REPO = Path(__file__).resolve().parents[2]
IV_HISTORY_PATH = REPO / "data/options/iv_history.parquet"

#: Observations of a name's own IV needed before a rank means anything.
#:
#: A percentile over five points is not a percentile. 60 sessions is a quarter,
#: which is the shortest window over which "high for this name" is a statement
#: about the name rather than about the fortnight.
MIN_OBSERVATIONS_FOR_RANK = 60

#: A contract must have traded, or its mark is a market maker's opinion rather
#: than a price. Zero open interest is the single strongest predictor of a
#: mark that bisection cannot use.
MIN_OPEN_INTEREST = 10

#: Widest bid-ask, as a fraction of mark, before the mid is meaningless.
#: NMM's front month is 9.5% wide on zero volume; AAPL's is under 1%.
MAX_RELATIVE_SPREAD = 0.25

#: Days to expiry for the "front" and "back" points on the term structure.
FRONT_MIN_DAYS = 14
BACK_MIN_DAYS = 60

#: Expirations to try before giving up on a name.
#:
#: Not a retry in the usual sense -- each is a different contract set. A thin
#: weekly can return an empty book while the monthly beside it is deep, so
#: stopping at the first empty one reported AAPL as having no liquid options.
MAX_EXPIRATIONS_TRIED = 4


@dataclass(frozen=True)
class OptionSurface:
    """What the option market is pricing for one underlying, right now."""

    symbol: str
    as_of: dt.date
    spot: float | None = None
    atm_iv: float | None = None
    back_iv: float | None = None
    skew: float | None = None
    term_slope: float | None = None
    vendor_atm_iv: float | None = None
    contracts_used: int = 0
    note: str | None = None

    @property
    def usable(self) -> bool:
        return self.atm_iv is not None

    @property
    def vendor_disagreement(self) -> float | None:
        """How far the broker's IV sits from the computed one, relatively.

        Kept rather than reconciled. A large gap says one of the two models is
        wrong about this contract, and that is information; silently preferring
        either would discard it.
        """
        if self.atm_iv is None or not self.vendor_atm_iv:
            return None
        return abs(self.vendor_atm_iv - self.atm_iv) / max(self.atm_iv, 1e-6)


def _f(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _payload(raw: Any) -> dict:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _usable_quote(quote: dict) -> tuple[float, float] | None:
    """Mark price and relative spread, or None if the contract is untrustworthy."""
    mark = _f(quote.get("mark_price")) or _f(quote.get("adjusted_mark_price"))
    bid, ask = _f(quote.get("bid_price")), _f(quote.get("ask_price"))
    oi = _f(quote.get("open_interest")) or 0.0
    if mark is None or mark <= 0 or bid is None or ask is None:
        return None
    if not 0 < bid <= mark <= ask or oi < MIN_OPEN_INTEREST:
        return None
    spread = (ask - bid) / mark if mark > 0 else 1.0
    if spread > MAX_RELATIVE_SPREAD or spread < 0:
        return None
    return mark, spread


def surface_for(
    symbol: str,
    spot: float,
    client: Any,
    *,
    as_of: dt.date | None = None,
    history: Sequence[float] = (),
) -> OptionSurface:
    """Build one underlying's surface from the broker.

    `client` is anything with `call_tool(name, arguments)`, so the repo's
    read-only MCP client drops in and a fake does too.
    """
    when = as_of or dt.date.today()

    def fail(note: str) -> OptionSurface:
        return OptionSurface(symbol=symbol, as_of=when, spot=spot, note=note)

    try:
        chains = _payload(
            client.call_tool("get_option_chains", {"underlying_symbol": symbol})
        )
        entries = (chains.get("data") or {}).get("chains") or []
        if not entries:
            return fail("no option chain")
        expirations = sorted(entries[0].get("expiration_dates") or [])
        if not expirations:
            return fail("chain carries no expirations")

        def candidates(min_days: int) -> list[str]:
            """Every expiration past the floor, nearest first.

            A LIST rather than the first match, because the first match is
            often empty. AAPL's 2026-10-05 weekly returns zero quotes for
            contracts that exist and are marked tradable, while its 09-21 and
            NMM's 10-16 both return full books. Thinly-listed weeklies are
            simply not quoted, and picking one and giving up reported "no
            liquid contracts" for AAPL -- a name with one of the deepest option
            markets in the world. Trying the next expiry costs one call.
            """
            out: list[str] = []
            for text in expirations:
                try:
                    date = dt.date.fromisoformat(text)
                except ValueError:
                    continue
                if (date - when).days >= min_days:
                    out.append(text)
            return out

        front_options = candidates(FRONT_MIN_DAYS)
        back_options = candidates(BACK_MIN_DAYS)
        if not front_options:
            return fail("no expiration beyond the front-month floor")

        vendor_by_expiry: dict[str, float | None] = {}

        def iv_at(expiration: str) -> tuple[float | None, float | None, float | None, int]:
            """(atm_iv, put_wing_iv, call_wing_iv, contracts) for one expiry."""
            raw = _payload(
                client.call_tool(
                    "get_option_instruments",
                    {"chain_symbol": symbol, "expiration_dates": expiration},
                )
            )
            rows = (raw.get("data") or {}).get("instruments") or []
            if not rows:
                return None, None, None, 0
            # Strikes chosen to SPAN moneyness, not to cluster at the money.
            #
            # The quote endpoint takes 20 instrument ids, and taking the 20
            # nearest strikes spends all of them within a couple of percent of
            # spot. That measures ATM IV well and leaves skew permanently None,
            # because skew is by definition a statement about the wings. The
            # first version of this did exactly that and reported skew n/a for
            # every name including AAPL.
            #
            # One strike per target level per type instead: the wings get
            # sampled, and 10 levels x 2 types fits the batch exactly.
            targets = (0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.12)
            chosen: list[dict] = []
            for kind in ("put", "call"):
                same = [r for r in rows if str(r.get("type")) == kind]
                for level in targets:
                    want = spot * level
                    near = min(
                        same,
                        key=lambda r: abs((_f(r.get("strike_price")) or 0) - want),
                        default=None,
                    )
                    if near is not None and near not in chosen:
                        chosen.append(near)
            rows = chosen[:20]
            ids = [r["id"] for r in rows if r.get("id")]
            if not ids:
                return None, None, None, 0
            quotes = _payload(
                client.call_tool("get_option_quotes", {"instrument_ids": ids})
            )
            results = (quotes.get("data") or {}).get("results") or []
            by_id = {
                (q.get("quote") or {}).get("instrument_id"): (q.get("quote") or {})
                for q in results
            }
            years = max((dt.date.fromisoformat(expiration) - when).days, 1) / 365.0

            atm: list[float] = []
            puts: list[tuple[float, float]] = []
            calls: list[tuple[float, float]] = []
            vendor: list[float] = []
            used = 0
            for row in rows:
                quote = by_id.get(row.get("id"))
                strike = _f(row.get("strike_price"))
                if not quote or not strike:
                    continue
                ok = _usable_quote(quote)
                if ok is None:
                    continue
                mark, _spread = ok
                kind = str(row.get("type") or "call")
                vol = implied_volatility(
                    mark, spot, strike, years, option_type=kind
                )
                if vol is None:
                    continue
                used += 1
                v = _f(quote.get("implied_volatility"))
                moneyness = strike / spot
                if 0.97 <= moneyness <= 1.03:
                    atm.append(vol)
                    if v and v > 0:
                        vendor.append(v)
                elif kind == "put" and 0.85 <= moneyness < 0.97:
                    puts.append((moneyness, vol))
                elif kind == "call" and 1.03 < moneyness <= 1.15:
                    calls.append((moneyness, vol))

            atm_iv = sum(atm) / len(atm) if atm else None
            put_iv = min(puts, key=lambda x: x[0])[1] if puts else None
            call_iv = max(calls, key=lambda x: x[0])[1] if calls else None
            vendor_by_expiry[expiration] = (
                sum(vendor) / len(vendor) if vendor else None
            )
            return atm_iv, put_iv, call_iv, used

        atm_iv = put_iv = call_iv = None
        used = 0
        vendor_atm = None
        tried: list[str] = []
        for expiration in front_options[:MAX_EXPIRATIONS_TRIED]:
            tried.append(expiration)
            atm_iv, put_iv, call_iv, used = iv_at(expiration)
            if atm_iv is not None:
                vendor_atm = vendor_by_expiry.get(expiration)
                break

        back_iv = None
        for expiration in back_options[:MAX_EXPIRATIONS_TRIED]:
            if expiration in tried or (tried and expiration <= tried[-1]):
                continue
            back_iv = iv_at(expiration)[0]
            if back_iv is not None:
                break

        if atm_iv is None:
            return fail(
                f"no contract survived the liquidity filter across "
                f"{len(tried)} expiration(s) {', '.join(tried)} "
                f"(open interest >= {MIN_OPEN_INTEREST}, spread <= "
                f"{MAX_RELATIVE_SPREAD:.0%})"
            )

        return OptionSurface(
            symbol=symbol,
            as_of=when,
            spot=spot,
            atm_iv=atm_iv,
            back_iv=back_iv,
            skew=skew_25_delta(put_iv, call_iv, atm_iv),
            term_slope=term_structure_slope(atm_iv, back_iv),
            vendor_atm_iv=vendor_atm,
            contracts_used=used,
        )
    except Exception as exc:  # a broker hiccup must not take down a scan
        return fail(f"surface unavailable: {type(exc).__name__}")


def load_iv_history(path: Path | None = None) -> dict[str, list[float]]:
    """Each symbol's stored ATM IV observations, oldest first."""
    import pandas as pd

    target = path or IV_HISTORY_PATH
    if not target.exists():
        return {}
    frame = pd.read_parquet(target).sort_values("as_of")
    return {
        symbol: [float(v) for v in group["atm_iv"] if v == v]
        for symbol, group in frame.groupby("symbol")
    }


def record_surface(
    surfaces: Sequence[OptionSurface], path: Path | None = None
) -> int:
    """Append today's observations so IV rank can exist tomorrow.

    One row per symbol per day, last write winning, because a scan run twice in
    a day must not count as two observations toward a percentile.
    """
    import pandas as pd

    usable = [s for s in surfaces if s.usable]
    if not usable:
        return 0
    target = path or IV_HISTORY_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    # Store every observed snapshot separately from the one-per-day rank input.
    # The observation clock is a receipt bound, never a venue timestamp.
    from dataclasses import asdict

    stamp = dt.datetime.now(dt.UTC).isoformat()
    with target.with_suffix(".observations.jsonl").open("a", encoding="utf-8") as log:
        for surface in usable:
            log.write(json.dumps({**asdict(surface), "observed_at": stamp,
                                  "source": "Robinhood chain snapshot", "venue_time": None,
                                  "flow": "UNKNOWN"}, default=str, allow_nan=False) + "\n")
    new = pd.DataFrame(
        [
            {
                "symbol": s.symbol,
                "as_of": s.as_of,
                "atm_iv": s.atm_iv,
                "back_iv": s.back_iv,
                "skew": s.skew,
                "term_slope": s.term_slope,
                "vendor_atm_iv": s.vendor_atm_iv,
                "contracts_used": s.contracts_used,
            }
            for s in usable
        ]
    )
    if target.exists():
        new = pd.concat([pd.read_parquet(target), new], ignore_index=True)
    new = new.drop_duplicates(subset=["symbol", "as_of"], keep="last")
    new.to_parquet(target, index=False)
    return len(usable)


def rank_for(symbol: str, surface: OptionSurface, history: dict[str, list[float]]) -> float | None:
    """IV rank, or None while the history is too short to mean anything."""
    observations = history.get(symbol, [])
    if len(observations) < MIN_OBSERVATIONS_FOR_RANK:
        return None
    return iv_rank(surface.atm_iv, observations)


#: How many names to enrich, against a 25-name shortlist.
#:
#: Wider than MAX_SURFACED on purpose. Enriching exactly the top 25 would give
#: the sixth dimension to ranks 1-25 and withhold it from rank 26, then let the
#: re-scored 25 reorder -- so a name could be pushed out by evidence its
#: neighbour was never offered. A 15-name cushion makes that edge effect
#: require a 15-place move rather than a 1-place one. It is not free: each name
#: is several broker calls, which is why it is 40 and not 200.
ENRICH_TOP_N = 40


def enrich(
    symbols: Sequence[str],
    spots: dict[str, float],
    client: Any,
    *,
    as_of: dt.date | None = None,
    history: dict[str, list[float]] | None = None,
    record: bool = True,
) -> tuple[dict[str, dict[str, float | None]], list[str], list[OptionSurface]]:
    """Option context for a shortlist, as scorecard-ready columns plus notes.

    Returns (columns, notes, surfaces). `columns` is keyed by symbol and holds
    only `iv_rank`, `skew` and `term_slope` -- the three things `score_row`
    reads. Nothing else crosses this boundary.

    The notes exist because the alternative is silence. Before this, every name
    scored on five dimensions and the digest said `options_risk -- no data`
    without distinguishing "this name has no options" from "the broker was
    unreachable" from "nobody ever wired the feed". Those have different fixes.
    """
    when = as_of or dt.date.today()
    known = history if history is not None else load_iv_history()

    columns: dict[str, dict[str, float | None]] = {}
    surfaces: list[OptionSurface] = []
    unusable: list[tuple[str, str]] = []

    for symbol in symbols:
        spot = spots.get(symbol)
        if not spot or spot <= 0:
            unusable.append((symbol, "no spot price"))
            continue
        surface = surface_for(symbol, spot, client, as_of=when)
        surfaces.append(surface)
        if not surface.usable:
            unusable.append((symbol, surface.note or "unusable"))
            continue
        columns[symbol] = {
            "iv_rank": rank_for(symbol, surface, known),
            "skew": surface.skew,
            "term_slope": surface.term_slope,
        }

    if record:
        record_surface(surfaces)

    notes: list[str] = []
    usable = len(columns)
    if usable:
        # IV rank is the component that cannot exist yet, and saying so stops a
        # reader assuming the dimension is fully evidenced when it is not.
        ranked = sum(1 for c in columns.values() if c.get("iv_rank") is not None)
        if ranked < usable:
            notes.append(
                f"option surfaces read for {usable} of {len(symbols)} names, but "
                f"IV RANK is available for only {ranked}: a percentile needs "
                f"{MIN_OBSERVATIONS_FOR_RANK} observations of a name's own IV and "
                "this feed started accumulating on 2026-09-20. Skew and term "
                "structure are live now; rank fills in over a quarter."
            )
    if unusable:
        shown = ", ".join(f"{s}" for s, _ in unusable[:6])
        more = ", ..." if len(unusable) > 6 else ""
        notes.append(
            f"no option surface for {len(unusable)} of {len(symbols)} surfaced "
            f"names ({shown}{more}) -- these are scored on five dimensions and "
            "shrunk toward neutral, which is NOT the same as their options "
            "saying nothing unusual"
        )
    if not usable and symbols:
        notes.append(
            "NO option surface could be built for any surfaced name. That is a "
            "feed problem rather than a market one -- check the broker token "
            "before reading options_risk as absent evidence."
        )
    return columns, notes, surfaces
