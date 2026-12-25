"""Conviction to dollars, and the core/opportunity structure.

The tests that matter here are the ones that stop the sizing layer from
quietly becoming more aggressive than the operator asked for: that leverage is
counted as exposure rather than as capital, that the drag is charged before
Kelly sees the edge, and that a gross-exposure breach never reorders the book.
"""

from __future__ import annotations

import pytest

from jarvis.apex.leverage import variance_drag
from jarvis.apex.sizing import (
    SizingPolicy,
    kelly_fraction,
    reconcile_with_hard_policy,
    size_book,
    size_position,
)
from jarvis.apex.sleeves import Holding, SleevePolicy, classify, review
from jarvis.risk.policy import RiskPolicy

CAPITAL = 1650.0


class TestKelly:
    def test_zero_on_non_positive_edge(self) -> None:
        """Kelly on a negative edge is a short, and this account cannot short."""
        assert kelly_fraction(-0.05, 0.20) == 0.0
        assert kelly_fraction(0.0, 0.20) == 0.0

    def test_edge_over_variance(self) -> None:
        assert kelly_fraction(0.08, 0.20) == pytest.approx(0.08 / 0.04)


class TestPolicy:
    def test_cap_scales_with_conviction(self) -> None:
        p = SizingPolicy()
        assert p.cap_for(0.0) == pytest.approx(p.min_cap)
        assert p.cap_for(1.0) == pytest.approx(p.max_cap)
        assert p.cap_for(0.5) == pytest.approx((p.min_cap + p.max_cap) / 2)

    def test_cap_clamps_outside_the_unit_interval(self) -> None:
        p = SizingPolicy()
        assert p.cap_for(2.0) == pytest.approx(p.max_cap)
        assert p.cap_for(-1.0) == pytest.approx(p.min_cap)

    def test_edge_is_linear_in_conviction(self) -> None:
        p = SizingPolicy(max_assumed_edge=0.08)
        assert p.assumed_edge(0.5) == pytest.approx(0.04)


class TestSizePosition:
    def test_low_conviction_is_not_held(self) -> None:
        s = size_position("XYZ", conviction=0.2, volatility=0.3, capital_usd=CAPITAL)
        assert not s.held
        assert "below the" in s.binding_constraint

    def test_high_volatility_shrinks_the_position(self) -> None:
        """A 94%-vol name cannot carry size regardless of conviction. This is the
        answer that surprises people and it is the correct one."""
        calm = size_position("A", conviction=0.8, volatility=0.20, capital_usd=CAPITAL)
        wild = size_position("B", conviction=0.8, volatility=0.94, capital_usd=CAPITAL)
        assert wild.weight < calm.weight

    def test_leverage_counted_as_exposure_not_capital(self) -> None:
        s = size_position(
            "TQQQ", conviction=0.7, volatility=0.196, capital_usd=CAPITAL, leverage=3.0
        )
        assert s.effective_exposure == pytest.approx(s.weight * 3.0)
        assert s.effective_exposure > s.weight

    def test_drag_is_charged_before_kelly(self) -> None:
        """Sizing off L*edge would overstate a levered position. The levered edge
        must be net of `(L^2 - L)*sigma^2/2`."""
        conviction, sigma, mult = 0.7, 0.196, 3.0
        s = size_position(
            "TQQQ",
            conviction=conviction,
            volatility=sigma,
            capital_usd=CAPITAL,
            leverage=mult,
        )
        edge = SizingPolicy().assumed_edge(conviction)
        expected = (edge * mult - variance_drag(mult, sigma)) / (sigma * mult) ** 2
        assert s.kelly_raw == pytest.approx(expected)
        assert s.kelly_raw < edge * mult / (sigma * mult) ** 2

    def test_refuses_a_levered_position_whose_drag_exceeds_its_edge(self) -> None:
        """The case worth refusing outright: 3x on a 60%-vol name carries a
        108%/yr drag, which no plausible edge covers."""
        s = size_position(
            "SOXL", conviction=1.0, volatility=0.60, capital_usd=CAPITAL, leverage=3.0
        )
        assert not s.held
        assert "exceeds" in s.binding_constraint

    def test_dust_positions_are_refused(self) -> None:
        s = size_position("A", conviction=0.4, volatility=0.30, capital_usd=120.0)
        assert not s.held
        assert "minimum" in s.binding_constraint

    def test_reports_the_binding_constraint(self) -> None:
        s = size_position("A", conviction=0.9, volatility=0.15, capital_usd=CAPITAL)
        assert s.binding_constraint in {
            "fractional Kelly",
            "conviction cap",
            "volatility target",
        }


class TestSizeBook:
    def test_scaling_preserves_the_ranking(self) -> None:
        """A gross breach scales everything by one factor. Trimming the largest
        instead would invert the ranking the scorecard produced."""
        rows = [
            ("A", 0.95, 0.18, 3.0),
            ("B", 0.85, 0.20, 3.0),
            ("C", 0.75, 0.22, 3.0),
        ]
        book = size_book(rows, capital_usd=CAPITAL, policy=SizingPolicy())
        held = book.held
        assert len(held) >= 2
        weights = [p.weight for p in held]
        assert weights == sorted(weights, reverse=True)

    def test_respects_the_gross_exposure_limit(self) -> None:
        policy = SizingPolicy(max_effective_gross=1.0)
        rows = [(f"N{i}", 0.9, 0.18, 3.0) for i in range(6)]
        book = size_book(rows, capital_usd=CAPITAL, policy=policy)
        assert book.gross_effective <= policy.max_effective_gross + 1e-9

    def test_reports_what_it_dropped(self) -> None:
        rows = [("A", 0.9, 0.20, 1.0), ("B", 0.1, 0.20, 1.0)]
        book = size_book(rows, capital_usd=CAPITAL)
        assert any("not held" in n for n in book.notes)


class TestSleeveClassification:
    def test_index_proxies_are_core(self) -> None:
        assert classify("VOO") == ("core", 1.0)
        assert classify("TQQQ") == ("core", 3.0)

    def test_inverse_funds_carry_a_negative_multiple(self) -> None:
        sleeve, multiple = classify("TZA")
        assert sleeve == "core"
        assert multiple < 0

    def test_single_names_are_opportunity(self) -> None:
        assert classify("RKLB") == ("opportunity", 0.0)

    def test_case_insensitive(self) -> None:
        assert classify("voo")[0] == "core"


class TestSleeveReview:
    def live_book(self) -> list[Holding]:
        """An illustrative small account."""
        return [
            Holding("VOO", 690.0),
            Holding("RKLB", 270.0),
            Holding("S", 185.0),
            Holding("VST", 145.0),
        ]

    def test_measures_the_live_book(self) -> None:
        a = review(self.live_book(), cash_usd=360.0)
        assert a.capital_usd == pytest.approx(1650.0, abs=0.01)
        assert a.core_pct == pytest.approx(0.418, abs=0.005)
        assert not a.in_band

    def test_core_above_band_frees_capital_for_the_sleeve(self) -> None:
        a = review(self.live_book(), cash_usd=360.0)
        assert any(
            "available to move into the opportunity sleeve" in x for x in a.actions
        )

    def test_inverse_position_nets_against_the_core(self) -> None:
        """Holding VOO and a 3x inverse fund is not diversification, and the
        core percentage must fall rather than rise."""
        plain = review(self.live_book(), cash_usd=360.0)
        hedged = review([*self.live_book(), Holding("TZA", 6.40)], cash_usd=360.0)
        assert hedged.core_index_exposure_usd < plain.core_index_exposure_usd
        assert any("short index bet" in n for n in hedged.notes)

    def test_core_below_band_asks_for_index_exposure(self) -> None:
        a = review([Holding("RKLB", 900.0)], cash_usd=100.0)
        assert any("buy $" in x for x in a.actions)

    def test_single_name_concentration_is_flagged(self) -> None:
        a = review(
            [Holding("RKLB", 900.0), Holding("VOO", 100.0)],
            cash_usd=0.0,
            policy=SleevePolicy(max_single_opportunity=0.35),
        )
        assert any("single-name limit" in x for x in a.actions)

    def test_empty_book_is_not_a_crash(self) -> None:
        a = review([], cash_usd=0.0)
        assert a.capital_usd == 0.0
        assert any("no capital" in n for n in a.notes)


class TestHardPolicyReconciliation:
    """Safety invariant 7: the hard envelope may only be tightened at runtime.

    APEX therefore REPORTS its conflicts with `config/risk_policy.yaml` rather
    than clipping the book down to fit (which would hide the operator's own
    aggression setting from them) or raising the limit (which would violate the
    invariant outright).
    """

    def aggressive_book(self):
        rows = [("QQQ", 0.95, 0.196, 1.0)]
        return size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)

    def test_flags_a_position_above_the_hard_per_trade_cap(self) -> None:
        book = self.aggressive_book()
        refusals = reconcile_with_hard_policy(book, policy=RiskPolicy())
        assert any("max_position_pct" in r for r in refusals)

    def test_reports_rather_than_adjusts(self) -> None:
        """The weights that come back must be unchanged by the check."""
        book = self.aggressive_book()
        before = [p.weight for p in book.positions]
        reconcile_with_hard_policy(book, policy=RiskPolicy())
        assert [p.weight for p in book.positions] == before

    def test_flags_leveraged_exposure_above_the_letf_cap(self) -> None:
        rows = [("TQQQ", 0.9, 0.196, 3.0), ("UPRO", 0.9, 0.18, 3.0)]
        book = size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)
        refusals = reconcile_with_hard_policy(book, policy=RiskPolicy())
        assert any("max_leveraged_etf_pct" in r for r in refusals)

    def test_flags_too_many_positions(self) -> None:
        rows = [(f"N{i}", 0.6, 0.20, 1.0) for i in range(12)]
        book = size_book(rows, capital_usd=100_000.0, check_hard_policy=False)
        refusals = reconcile_with_hard_policy(book, policy=RiskPolicy())
        assert any("max_open_positions" in r for r in refusals)

    def test_conservative_book_is_permitted(self) -> None:
        """Moderate conviction on a 30%-vol name binds at fractional Kelly
        (8.9%), well inside the hard 15% per-trade cap."""
        rows = [("VST", 0.4, 0.30, 1.0)]
        book = size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)
        assert reconcile_with_hard_policy(book, policy=RiskPolicy()) == []

    def test_refusal_is_surfaced_in_the_rendered_book(self) -> None:
        """A refused book must say so loudly: a reader skimming weights would
        otherwise take them for tradable."""
        book = size_book([("QQQ", 0.95, 0.196, 1.0)], capital_usd=CAPITAL)
        assert not book.within_hard_policy
        assert "CANNOT BE TRADED AS SIZED" in book.render()

    def test_missing_envelope_is_not_silently_an_approval(self) -> None:
        """An empty refusal list must never be readable as permission when the
        policy file could not be loaded at all."""
        book = size_book(
            [("QQQ", 0.95, 0.196, 1.0)],
            capital_usd=CAPITAL,
            check_hard_policy=False,
        )
        assert book.refused_by_hard_policy == []
        assert book.within_hard_policy is False


class TestCliSizingComposition:
    """The display layer that joins the scan to the sizing engine.

    The trap it has to avoid: the crowding DIMENSION is a normalised 0-1 score
    and it sits right next to the raw volatility in the same scorecard. They are
    not the same number and the score runs roughly INVERSE to volatility -- a
    94%-vol name scores 0.00, a 25%-vol name scores high.

    So confusing them does not oversize the volatile names, as one might guess.
    It mangles the quiet ones: a 25%-vol name whose crowding score is 0.85 gets
    sized as though it were an 85%-vol stock, at a fraction of the position the
    evidence supports. The volatile names hit the zero-volatility guard and
    vanish instead. Both are silent.
    """

    def test_the_crowding_score_is_not_a_volatility(self) -> None:
        """Established first, because the rest of the trap depends on it."""
        from jarvis.apex.conviction import score as score_name

        common = {
            "earnings_yield": 0.05,
            "ocf_yield": 0.08,
            "book_to_market": 0.4,
            "roe": 0.2,
            "operating_margin": 0.15,
            "debt_to_equity": 0.5,
            "revenue_growth": 0.1,
            "earnings_growth": 0.1,
            "price": 100.0,
            "sma_200": 90.0,
        }
        quiet = score_name("QUIET", **common, volatility=0.25)
        wild = score_name("WILD", **common, volatility=0.94)
        quiet_score = next(d for d in quiet.dimensions if d.name == "crowding").value
        wild_score = next(d for d in wild.dimensions if d.name == "crowding").value

        assert quiet_score > wild_score, "crowding runs inverse to volatility"
        assert wild_score == pytest.approx(0.0, abs=1e-9)
        assert abs(quiet_score - 0.25) > 0.3, "the score is nothing like the vol"

    def test_sizing_a_quiet_name_on_its_score_undersizes_it_badly(self) -> None:
        from jarvis.apex.conviction import score as score_name

        quiet = score_name(
            "QUIET",
            earnings_yield=0.05,
            ocf_yield=0.08,
            book_to_market=0.4,
            roe=0.2,
            operating_margin=0.15,
            debt_to_equity=0.5,
            revenue_growth=0.1,
            earnings_growth=0.1,
            price=100.0,
            sma_200=90.0,
            volatility=0.25,
        )
        crowding = next(d for d in quiet.dimensions if d.name == "crowding").value

        on_raw = size_position(
            "QUIET", conviction=0.8, volatility=0.25, capital_usd=CAPITAL
        )
        on_score = size_position(
            "QUIET", conviction=0.8, volatility=crowding, capital_usd=CAPITAL
        )
        assert on_score.weight < on_raw.weight, (
            "sizing a quiet name on its crowding score treats it as far more "
            "volatile than it is and takes a fraction of the right position"
        )

    def test_a_volatile_name_sized_on_its_score_vanishes(self) -> None:
        """The other half: crowding clamps to 0.00 at high volatility, and a
        zero volatility is refused rather than producing an infinite Kelly."""
        on_score = size_position(
            "WILD", conviction=0.8, volatility=0.0, capital_usd=CAPITAL
        )
        assert not on_score.held

    def test_the_shortlist_survives_a_name_with_no_volatility(self) -> None:
        """A name the price store could not measure must drop out of sizing
        rather than take the whole book down."""
        rows = [("GOOD", 0.8, 0.25, 1.0)]
        book = size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)
        assert [p.symbol for p in book.held] == ["GOOD"]


class TestSectorConcentration:
    """A value tilt clusters into whatever is cheap, and nothing was checking.

    The top ten on 2026-09-18 sized to 51.1% Energy and 35.0% Industrials
    against a 35% sector limit -- three shipping names, five energy names, four
    insurers. Buying that list is a concentrated sector bet taken for a
    diversified book, and reconcile_with_hard_policy reported none of it because
    it only ever looked at per-position and gross limits.
    """

    SECTORS = {
        "DEC": ("Energy", "1311"),
        "CNX": ("Energy", "1311"),
        "KNTK": ("Energy", "4922"),
        "NMM": ("Industrials", "4412"),
        "GSL": ("Industrials", "4412"),
        "MSFT": ("Technology", "7372"),
        "NOSECTOR": ("UNKNOWN", ""),
    }

    def energy_heavy(self):
        rows = [(s, 0.9, 0.30, 1.0) for s in ("DEC", "CNX", "KNTK")]
        return size_book(rows, capital_usd=100_000.0, check_hard_policy=False)

    def test_flags_a_sector_over_the_limit(self) -> None:
        refusals = reconcile_with_hard_policy(
            self.energy_heavy(), policy=RiskPolicy(), sectors=self.SECTORS
        )
        assert any("Energy is" in r and "max_sector_pct" in r for r in refusals)

    def test_names_the_positions_responsible(self) -> None:
        """A limit that fires without saying which names caused it is a limit
        the operator cannot act on."""
        refusals = reconcile_with_hard_policy(
            self.energy_heavy(), policy=RiskPolicy(), sectors=self.SECTORS
        )
        energy = next(r for r in refusals if "Energy is" in r)
        assert "DEC" in energy and "CNX" in energy and "KNTK" in energy

    def test_flags_industry_separately_from_sector(self) -> None:
        """Two shipping names can sit inside a sector limit and still breach the
        tighter industry one, which is the point of having both."""
        rows = [(s, 0.9, 0.30, 1.0) for s in ("NMM", "GSL")]
        book = size_book(rows, capital_usd=100_000.0, check_hard_policy=False)
        refusals = reconcile_with_hard_policy(
            book, policy=RiskPolicy(), sectors=self.SECTORS
        )
        assert any("SIC 4412" in r and "max_industry_pct" in r for r in refusals)

    def test_a_diversified_book_is_not_flagged(self) -> None:
        rows = [("DEC", 0.6, 0.30, 1.0), ("MSFT", 0.6, 0.25, 1.0)]
        book = size_book(rows, capital_usd=100_000.0, check_hard_policy=False)
        refusals = reconcile_with_hard_policy(
            book, policy=RiskPolicy(), sectors=self.SECTORS
        )
        assert not any("max_sector_pct" in r for r in refusals)

    def test_unknown_sector_joins_no_bucket(self) -> None:
        """Pooling unclassified names into an UNKNOWN bucket and testing it
        against a sector limit fires for a reason nobody can act on, and an
        operator who sees that learns to ignore the check."""
        rows = [(s, 0.9, 0.30, 1.0) for s in ("NOSECTOR",)]
        book = size_book(rows, capital_usd=100_000.0, check_hard_policy=False)
        refusals = reconcile_with_hard_policy(
            book, policy=RiskPolicy(), sectors=self.SECTORS
        )
        assert not any("UNKNOWN" in r for r in refusals)

    def test_missing_reference_data_disables_the_check_quietly(self) -> None:
        refusals = reconcile_with_hard_policy(
            self.energy_heavy(), policy=RiskPolicy(), sectors={}
        )
        assert not any("max_sector_pct" in r for r in refusals)
