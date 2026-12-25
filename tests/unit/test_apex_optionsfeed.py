"""The option surface feed, tested on refusals rather than on numbers.

Every test uses a fake client. The point is not to re-verify Black-Scholes --
`test_apex_greeks.py` does that -- but to pin the decisions this module makes
about which contracts it is willing to stand behind, and what it reports when
the answer is none of them.
"""

from __future__ import annotations

import datetime as dt

from jarvis.apex.optionsfeed import (
    MAX_RELATIVE_SPREAD,
    MIN_OBSERVATIONS_FOR_RANK,
    MIN_OPEN_INTEREST,
    OptionSurface,
    _usable_quote,
    rank_for,
    surface_for,
)

TODAY = dt.date(2026, 9, 20)
SPOT = 100.0


def _quote(instrument_id, *, mark=5.0, bid=4.9, ask=5.1, oi=500, iv=None):
    return {
        "instrument_id": instrument_id,
        "mark_price": str(mark),
        "bid_price": str(bid),
        "ask_price": str(ask),
        "open_interest": oi,
        "implied_volatility": iv,
    }


class FakeClient:
    """Chains, instruments and quotes, wired so expiries can be made empty."""

    def __init__(self, *, expirations=None, empty_expirations=(), oi=500,
                 bid=4.9, ask=5.1):
        # `is None`, not `or`: a test passing [] means "no expirations",
        # and `or` would silently hand it the defaults instead.
        self.expirations = (
            ["2026-10-09", "2026-10-16", "2026-12-18"]
            if expirations is None
            else expirations
        )
        self.empty = set(empty_expirations)
        self.oi, self.bid, self.ask = oi, bid, ask
        self.calls: list[tuple[str, dict]] = []

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "get_option_chains":
            return {"data": {"chains": [{"id": "c1", "expiration_dates": self.expirations}]}}
        if name == "get_option_instruments":
            exp = arguments.get("expiration_dates")
            if exp in self.empty:
                return {"data": {"instruments": []}}
            rows = []
            for strike in range(80, 121, 5):
                for kind in ("call", "put"):
                    rows.append({
                        "id": f"{exp}-{strike}-{kind}",
                        "strike_price": f"{strike}.0",
                        "type": kind,
                        "expiration_date": exp,
                    })
            return {"data": {"instruments": rows}}
        if name == "get_option_quotes":
            ids = arguments["instrument_ids"]
            return {
                "data": {
                    "results": [
                        {"quote": _quote(i, mark=5.0, bid=self.bid, ask=self.ask,
                                         oi=self.oi, iv="0.25")}
                        for i in ids
                    ]
                }
            }
        raise AssertionError(f"unexpected tool {name}")


class TestUsableQuote:
    """The gate that decides whether a mark can be trusted at all."""

    def test_a_tight_liquid_quote_passes(self):
        assert _usable_quote(_quote("x")) is not None

    def test_zero_open_interest_is_refused(self):
        """A mark with no open interest is a maker's opinion, not a price."""
        assert _usable_quote(_quote("x", oi=0)) is None

    def test_a_wide_spread_is_refused(self):
        """NMM's front month: 36.20 x 39.80 on a 38.00 mark, ~9.5% wide."""
        wide = _quote("x", mark=38.0, bid=20.0, ask=56.0)
        assert _usable_quote(wide) is None

    def test_the_spread_ceiling_is_where_it_claims_to_be(self):
        inside = _quote("x", mark=10.0, bid=10.0 - MAX_RELATIVE_SPREAD * 10.0 / 2,
                        ask=10.0 + MAX_RELATIVE_SPREAD * 10.0 / 2)
        assert _usable_quote(inside) is not None

    def test_a_missing_mark_is_refused_rather_than_guessed(self):
        q = _quote("x")
        q["mark_price"] = None
        q["adjusted_mark_price"] = None
        assert _usable_quote(q) is None

    def test_open_interest_threshold_is_respected_exactly(self):
        assert _usable_quote(_quote("x", oi=MIN_OPEN_INTEREST)) is not None
        assert _usable_quote(_quote("x", oi=MIN_OPEN_INTEREST - 1)) is None


class TestSurface:
    def test_a_liquid_chain_produces_an_atm_volatility(self):
        surface = surface_for("AAPL", SPOT, FakeClient(), as_of=TODAY)
        assert surface.usable
        assert surface.atm_iv is not None and surface.atm_iv > 0

    def test_an_empty_expiry_falls_through_to_the_next(self):
        """A thin weekly must not condemn a name with a deep monthly.

        AAPL's 2026-10-05 returns zero quotes while 09-21 returns a full book;
        stopping at the first empty expiry reported the deepest option market in
        the world as having no liquid contracts.
        """
        client = FakeClient(empty_expirations={"2026-10-09"})
        surface = surface_for("AAPL", SPOT, client, as_of=TODAY)
        assert surface.usable
        asked = [a.get("expiration_dates") for n, a in client.calls
                 if n == "get_option_instruments"]
        assert "2026-10-09" in asked and "2026-10-16" in asked

    def test_an_illiquid_chain_returns_none_and_says_why(self):
        surface = surface_for("NMM", SPOT, FakeClient(oi=0), as_of=TODAY)
        assert not surface.usable
        assert surface.atm_iv is None
        assert "liquidity filter" in (surface.note or "")
        # The note must name what was tried, or the operator cannot tell a thin
        # name from a broken fetch.
        assert "expiration" in (surface.note or "")

    def test_a_broker_failure_degrades_instead_of_raising(self):
        class Broken:
            def call_tool(self, name, arguments):
                raise RuntimeError("broker unreachable")

        surface = surface_for("AAPL", SPOT, Broken(), as_of=TODAY)
        assert not surface.usable
        assert "RuntimeError" in (surface.note or "")

    def test_a_chain_with_no_expirations_is_reported_not_crashed(self):
        surface = surface_for("X", SPOT, FakeClient(expirations=[]), as_of=TODAY)
        assert not surface.usable
        assert "expiration" in (surface.note or "")

    def test_the_vendor_iv_is_kept_as_a_crosscheck_not_used(self):
        """Computed IV is what the scorecard sees; the vendor's is evidence."""
        surface = surface_for("AAPL", SPOT, FakeClient(), as_of=TODAY)
        assert surface.usable
        # Both present and separately addressable.
        assert surface.vendor_atm_iv is not None
        assert surface.vendor_atm_iv == 0.25
        assert surface.atm_iv != surface.vendor_atm_iv
        assert surface.vendor_disagreement is not None


class TestIvRank:
    """The honest asymmetry: skew is available today, rank is not."""

    def test_rank_is_none_until_the_history_is_long_enough(self):
        surface = OptionSurface("AAPL", TODAY, atm_iv=0.25)
        short = {"AAPL": [0.2] * (MIN_OBSERVATIONS_FOR_RANK - 1)}
        assert rank_for("AAPL", surface, short) is None

    def test_rank_appears_once_there_are_enough_observations(self):
        surface = OptionSurface("AAPL", TODAY, atm_iv=0.40)
        history = {"AAPL": [0.10 + i * 0.001 for i in range(MIN_OBSERVATIONS_FOR_RANK)]}
        rank = rank_for("AAPL", surface, history)
        assert rank is not None and 0.0 <= rank <= 1.0

    def test_an_unknown_symbol_has_no_rank_rather_than_a_default(self):
        """Absence must not be laundered into a neutral 0.5."""
        surface = OptionSurface("NEW", TODAY, atm_iv=0.3)
        assert rank_for("NEW", surface, {}) is None


class TestEnrich:
    """The shortlist pass: columns the scorecard reads, and notes when it can't."""

    def test_only_the_three_scorecard_columns_cross_the_boundary(self):
        """Nothing else from a surface may reach score_row."""
        from jarvis.apex.optionsfeed import enrich

        columns, _, _ = enrich(
            ["AAPL"], {"AAPL": SPOT}, FakeClient(), as_of=TODAY,
            history={}, record=False,
        )
        assert set(columns["AAPL"]) == {"iv_rank", "skew", "term_slope"}

    def test_iv_rank_is_none_and_the_note_says_why(self):
        """A reader must not take a live surface for a fully evidenced one."""
        from jarvis.apex.optionsfeed import enrich

        columns, notes, _ = enrich(
            ["AAPL"], {"AAPL": SPOT}, FakeClient(), as_of=TODAY,
            history={}, record=False,
        )
        assert columns["AAPL"]["iv_rank"] is None
        assert any("IV RANK" in n and "60 observations" in n for n in notes)

    def test_names_without_a_surface_are_named_not_silently_dropped(self):
        from jarvis.apex.optionsfeed import enrich

        columns, notes, _ = enrich(
            ["NMM"], {"NMM": SPOT}, FakeClient(oi=0), as_of=TODAY,
            history={}, record=False,
        )
        assert columns == {}
        text = " ".join(notes)
        assert "NMM" in text
        # The distinction that matters: absent evidence is not neutral evidence.
        assert "NOT the same as their options saying nothing unusual" in text

    def test_a_total_failure_is_called_a_feed_problem(self):
        """All names failing is about the feed, not about the market."""
        from jarvis.apex.optionsfeed import enrich

        _, notes, _ = enrich(
            ["A", "B"], {"A": SPOT, "B": SPOT}, FakeClient(oi=0), as_of=TODAY,
            history={}, record=False,
        )
        assert any("feed problem rather than a market one" in n for n in notes)

    def test_a_missing_spot_price_is_reported_not_guessed(self):
        from jarvis.apex.optionsfeed import enrich

        columns, notes, _ = enrich(
            ["X"], {}, FakeClient(), as_of=TODAY, history={}, record=False,
        )
        assert columns == {}
        assert any("X" in n for n in notes)

    def test_rank_appears_once_a_name_has_enough_history(self):
        from jarvis.apex.optionsfeed import MIN_OBSERVATIONS_FOR_RANK, enrich

        history = {"AAPL": [0.2 + i * 0.001 for i in range(MIN_OBSERVATIONS_FOR_RANK)]}
        columns, _, _ = enrich(
            ["AAPL"], {"AAPL": SPOT}, FakeClient(), as_of=TODAY,
            history=history, record=False,
        )
        assert columns["AAPL"]["iv_rank"] is not None


def test_the_enrichment_band_is_wider_than_the_shortlist():
    """Or a name could be pushed out by evidence its neighbour never got.

    ENRICH_TOP_N must exceed MAX_SURFACED, and the caller must rank WITHOUT the
    surfacing cap to reach it -- slicing rank()'s already-truncated output to 40
    silently yields 25, which is what the first version did.
    """
    from jarvis.apex.optionsfeed import ENRICH_TOP_N
    from jarvis.apex.scan import MAX_SURFACED

    assert ENRICH_TOP_N > MAX_SURFACED
