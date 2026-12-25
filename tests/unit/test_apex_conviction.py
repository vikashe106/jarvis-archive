"""The option maths and the conviction scorecard.

Two things carry most of the risk here and get most of the tests.

The Black-Scholes layer is checked against closed-form identities -- put-call
parity, finite-difference greeks, round-tripping a price back to the volatility
that produced it -- rather than against remembered constants, because a
remembered constant passes happily next to a sign error elsewhere in the file.

The scorecard is checked for what it must REFUSE to do: impute a missing
dimension to neutral, let a NaN through as a number, or report a composite for a
name it barely has evidence on. Those are the failure modes that would move real
money while looking like a working system.
"""

from __future__ import annotations

import math

import pytest

from jarvis.apex import greeks as g
from jarvis.apex.conviction import (
    MIN_COVERAGE,
    SOLVENCY_FLOOR,
    DimensionWeights,
    score,
)

NAN = float("nan")


class TestBlackScholes:
    def test_matches_the_textbook_case(self) -> None:
        call = g.black_scholes_price(100, 100, 1, 0.2, rate=0.05, option_type="call")
        put = g.black_scholes_price(100, 100, 1, 0.2, rate=0.05, option_type="put")
        assert call == pytest.approx(10.4506, abs=1e-4)
        assert put == pytest.approx(5.5735, abs=1e-4)

    def test_put_call_parity(self) -> None:
        """C - P == S - K*exp(-rT), which no amount of sign confusion survives."""
        for strike in (80, 100, 125):
            call = g.black_scholes_price(
                100, strike, 0.5, 0.3, rate=0.05, option_type="call"
            )
            put = g.black_scholes_price(
                100, strike, 0.5, 0.3, rate=0.05, option_type="put"
            )
            assert call - put == pytest.approx(
                100 - strike * math.exp(-0.05 * 0.5), abs=1e-9
            )

    def test_expired_option_is_worth_intrinsic_only(self) -> None:
        """Time value must not be invented for a contract that has none. This is
        the branch that fired on every contract in AAPL's last data date, all of
        which sat at zero days to expiry."""
        assert g.black_scholes_price(110, 100, 0.0, 0.3) == pytest.approx(10.0)
        assert g.black_scholes_price(
            90, 100, 0.0, 0.3, option_type="put"
        ) == pytest.approx(10.0)


class TestImpliedVolatility:
    def test_round_trips(self) -> None:
        for vol in (0.12, 0.35, 0.90):
            price = g.black_scholes_price(100, 105, 0.5, vol, rate=0.03)
            assert g.implied_volatility(price, 100, 105, 0.5, rate=0.03) == pytest.approx(
                vol, abs=1e-4
            )

    def test_rejects_penny_prints(self) -> None:
        """A one-cent mark is inside its own spread and solves to a huge IV.
        `data/options/bars/` is full of them."""
        assert g.implied_volatility(0.01, 100, 200, 0.01) is None

    def test_rejects_prices_outside_the_no_arbitrage_band(self) -> None:
        assert g.implied_volatility(200.0, 100, 100, 1.0) is None

    def test_rejects_expired_contracts(self) -> None:
        assert g.implied_volatility(5.0, 100, 100, 0.0) is None

    def test_rejects_nan(self) -> None:
        assert g.implied_volatility(NAN, 100, 100, 1.0) is None


class TestGreeks:
    def test_delta_matches_finite_difference(self) -> None:
        h = 1e-5
        approx = (
            g.black_scholes_price(100 + h, 100, 1, 0.2, rate=0.05)
            - g.black_scholes_price(100 - h, 100, 1, 0.2, rate=0.05)
        ) / (2 * h)
        computed = g.greeks(100, 100, 1, 0.2, rate=0.05)
        assert computed is not None
        assert computed.delta == pytest.approx(approx, abs=1e-5)

    def test_call_and_put_delta_differ_by_one(self) -> None:
        call = g.greeks(100, 100, 1, 0.2, option_type="call")
        put = g.greeks(100, 100, 1, 0.2, option_type="put")
        assert call is not None and put is not None
        assert call.delta - put.delta == pytest.approx(1.0, abs=1e-12)

    def test_gamma_and_vega_peak_at_the_money(self) -> None:
        """Observed in the real AAPL chain and required by the maths."""
        at = g.greeks(100, 100, 0.25, 0.25)
        away = g.greeks(100, 130, 0.25, 0.25)
        assert at is not None and away is not None
        assert at.gamma > away.gamma
        assert at.vega > away.vega

    def test_long_option_theta_is_negative(self) -> None:
        for option_type in ("call", "put"):
            result = g.greeks(100, 100, 0.25, 0.25, option_type=option_type)
            assert result is not None
            assert result.theta < 0

    def test_none_past_expiry(self) -> None:
        assert g.greeks(100, 100, 0.0, 0.2) is None


class TestDerivedSignals:
    def test_iv_rank_needs_a_real_sample(self) -> None:
        assert g.iv_rank(0.3, [0.2, 0.4]) is None

    def test_iv_rank_positions_within_the_range(self) -> None:
        history = [0.1 + 0.01 * i for i in range(40)]
        assert g.iv_rank(min(history), history) == pytest.approx(0.0)
        assert g.iv_rank(max(history), history) == pytest.approx(1.0)

    def test_nan_never_becomes_a_number(self) -> None:
        """An empty pandas slice averages to NaN, and NaN passes every ordinary
        guard silently. Each of these must be an explicit absence instead."""
        assert g.term_structure_slope(NAN, NAN) is None
        assert g.skew_25_delta(NAN, 0.2, 0.2) is None
        assert g.iv_minus_realized(NAN, 0.2) is None
        assert g.iv_rank(NAN, [0.2] * 40) is None

    def test_term_structure_sign(self) -> None:
        assert g.term_structure_slope(0.30, 0.24) < 0  # backwardation
        assert g.term_structure_slope(0.24, 0.30) > 0


class TestConvictionScorecard:
    def full_inputs(self) -> dict[str, float]:
        return {
            "earnings_yield": 0.05,
            "ocf_yield": 0.08,
            "book_to_market": 0.4,
            "roe": 0.20,
            "operating_margin": 0.15,
            "debt_to_equity": 0.5,
            "accruals": -0.02,
            "revenue_growth": 0.10,
            "earnings_growth": 0.12,
            "price": 100.0,
            "sma_200": 90.0,
            "volatility": 0.30,
            "beta": 1.1,
        }

    def test_scores_a_fully_evidenced_name(self) -> None:
        result = score("OK", **self.full_inputs())
        assert result.scored
        assert 0.0 <= result.composite <= 1.0

    def test_refuses_to_score_on_thin_evidence(self) -> None:
        result = score("THIN", earnings_yield=0.05)
        assert not result.scored
        assert result.coverage < MIN_COVERAGE

    def test_missing_dimension_is_not_imputed_to_neutral(self) -> None:
        """The core contract. A name with no option data must not be scored as
        though its options had said nothing unusual."""
        result = score("NOOPT", **self.full_inputs())
        assert "options_risk" in result.missing
        assert any("not directly comparable" in n for n in result.notes)

    def test_nan_inputs_are_absences_not_values(self) -> None:
        inputs = dict.fromkeys(self.full_inputs(), NAN)
        result = score("NANS", **inputs)
        assert not result.scored

    def test_a_single_nan_does_not_poison_the_composite(self) -> None:
        inputs = self.full_inputs()
        inputs["roe"] = NAN
        result = score("PARTIAL", **inputs)
        assert result.scored
        assert math.isfinite(result.composite)

    def test_solvency_floor_vetoes_rather_than_averages(self) -> None:
        """A cheap price on an unsound balance sheet must not average out to a
        respectable score on the strength of the other dimensions."""
        result = score(
            "DISTRESSED",
            earnings_yield=0.30,
            ocf_yield=0.40,
            book_to_market=2.0,
            roe=-2.0,
            operating_margin=-1.5,
            debt_to_equity=9.0,
            accruals=0.5,
            revenue_growth=0.5,
            earnings_growth=0.5,
            price=10.0,
            sma_200=9.0,
            volatility=0.5,
            beta=1.0,
        )
        assert result.scored
        assert result.composite <= SOLVENCY_FLOOR
        assert any("vetoed" in n for n in result.notes)

    def test_options_risk_lowers_conviction_and_never_raises_direction(self) -> None:
        """High IV rank, steep skew and backwardation are risk, not a view."""
        calm = score(
            "CALM", **self.full_inputs(), iv_rank_value=0.1, skew=0.05, term_slope=0.10
        )
        stressed = score(
            "STRESS",
            **self.full_inputs(),
            iv_rank_value=0.95,
            skew=0.35,
            term_slope=-0.15,
        )
        assert stressed.composite < calm.composite

    def test_trend_is_weighted_low_on_purpose(self) -> None:
        """Ranking on 'has already gone up' is the thing this project most
        thoroughly established does not predict returns here."""
        weights = DimensionWeights()
        assert weights.trend <= 0.10
        assert weights.valuation > weights.trend
        assert weights.quality > weights.trend

    def test_render_always_carries_the_caveat(self) -> None:
        """The composite must not be quotable without its disclaimer."""
        for result in (score("OK", **self.full_inputs()), score("THIN")):
            assert "NOT a calibrated expected return" in result.render()

    def test_evidence_is_shown_for_every_scored_dimension(self) -> None:
        result = score("OK", **self.full_inputs())
        rendered = result.render()
        assert "ROE 20.0%" in rendered
        assert "E/P 5.0%" in rendered


class TestCurrencyAndAdsGuard:
    """The documented, recurring failure this data produces.

    Foreign private issuers file in their own currency and `parse_company_facts`
    pools every unit into one list, so a CNY net income over a USD market cap
    inflates the earnings yield by the exchange rate. Ledger entry 46 records
    five of the value screen's top six being artifact, and the first version of
    the APEX scan reproduced it exactly: TCOM ranked first at 0.81 on a 109%
    earnings yield.
    """

    def test_tcom_is_not_scored_as_cheap(self) -> None:
        result = score(
            "TCOM",
            earnings_yield=1.090287,
            ocf_yield=0.470873,
            book_to_market=5.593818,
            roe=0.194909,
            operating_margin=0.20,
            debt_to_equity=0.8,
            revenue_growth=0.15,
            earnings_growth=0.2,
            price=60.0,
            sma_200=55.0,
            volatility=0.4,
            beta=1.2,
        )
        assert "valuation" in result.missing
        assert any("implausible" in n for n in result.notes)

    def test_one_inflated_ratio_condemns_the_others(self) -> None:
        """They share the denominator that is wrong. Dropping them one at a time
        let TCOM keep a 47% cash-flow yield after its 109% earnings yield went,
        and score 1.00 on valuation from the survivor."""
        result = score(
            "FX",
            earnings_yield=1.5,
            ocf_yield=0.30,
            book_to_market=1.0,
            roe=0.2,
            operating_margin=0.2,
            debt_to_equity=1.0,
            revenue_growth=0.1,
            earnings_growth=0.1,
            price=10.0,
            sma_200=9.0,
            volatility=0.3,
            beta=1.0,
        )
        assert "valuation" in result.missing

    def test_negative_book_value_does_not_condemn_the_group(self) -> None:
        """Booking Holdings really does carry negative shareholders' equity. An
        FX error inflates a ratio; it cannot make one negative, so a negative
        book-to-market is a fact about the balance sheet and must not throw away
        a perfectly sane earnings yield alongside it."""
        result = score(
            "BKNG",
            earnings_yield=0.036,
            ocf_yield=0.063,
            book_to_market=-0.058,
            roe=2.847,
            operating_margin=0.31,
            debt_to_equity=22.47,
            revenue_growth=0.11,
            earnings_growth=0.2,
            price=5000.0,
            sma_200=4800.0,
            volatility=0.28,
            beta=1.1,
        )
        assert "valuation" not in result.missing
        assert "E/P 3.6%" in result.render()

    def test_a_clean_domestic_filer_is_untouched(self) -> None:
        result = score(
            "CLEAN",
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
            volatility=0.3,
            beta=1.0,
        )
        assert not any("implausible" in n for n in result.notes)
        assert "valuation" not in result.missing


class TestRejectionAttribution:
    """A diagnostic that names the wrong cause is worse than no diagnostic.

    The band covers eight fields and an earlier version blamed every rejection
    on "a non-USD filer or an ADS ratio". That is only ever true of the
    market-cap-denominated ratios. Growth, ROE, margin and debt-to-equity are
    filing-over-filing, and the currency cancels in them -- which is precisely
    what the currency guard relies on.

    Star Bulk Carriers reports +40,515% earnings growth, a near-zero prior-year
    base. Telling the operator that is probably a foreign filer sends them to an
    FX table to explain a base effect.
    """

    BASE = {
        "roe": 0.20,
        "operating_margin": 0.15,
        "debt_to_equity": 0.5,
        "price": 100.0,
        "sma_200": 90.0,
        "volatility": 0.3,
    }

    def test_a_base_effect_is_not_blamed_on_currency(self) -> None:
        result = score(
            "SBLK",
            earnings_yield=0.05,
            ocf_yield=0.08,
            book_to_market=0.4,
            revenue_growth=0.34,
            earnings_growth=405.15,
            **self.BASE,
        )
        note = next(n for n in result.notes if "implausible" in n)
        assert "prior-year base" in note
        assert "non-USD filer" not in note
        assert "earnings_growth" in note

    def test_a_market_cap_ratio_still_points_at_currency(self) -> None:
        result = score(
            "FOREIGN",
            earnings_yield=1.09,
            ocf_yield=0.08,
            book_to_market=0.4,
            revenue_growth=0.1,
            earnings_growth=0.1,
            **self.BASE,
        )
        note = next(n for n in result.notes if "implausible" in n)
        assert "non-USD filer" in note or "ADS ratio" in note
        assert "earnings_yield" in note

    def test_both_causes_are_reported_separately(self) -> None:
        """One name can have each kind of fault, and collapsing them into one
        sentence is how the wrong cause gets attached to the wrong field."""
        result = score(
            "BOTH",
            earnings_yield=1.09,
            ocf_yield=0.08,
            book_to_market=0.4,
            revenue_growth=0.1,
            earnings_growth=405.15,
            **self.BASE,
        )
        notes = [n for n in result.notes if "implausible" in n]
        assert len(notes) == 2
        currency = next(n for n in notes if "non-USD filer" in n)
        base = next(n for n in notes if "prior-year base" in n)
        assert "earnings_yield" in currency and "earnings_growth" not in currency
        assert "earnings_growth" in base and "earnings_yield" not in base


class TestRejectionCauseBySign:
    """A negative market-cap ratio is not a currency problem.

    FX errors multiply by an exchange rate and ADS errors by a share ratio.
    Both factors are positive, so neither can flip a sign. A negative
    book-to-market is negative book equity, which sustained buybacks and
    accumulated deficits both produce -- MTCH and KNTK both carry one, and both
    are US filers reporting USD.

    A diagnostic that names the wrong cause is worse than no diagnostic,
    because it sends the reader to look at an FX table that is fine.
    """

    def _notes(self, **overrides):
        base = dict(
            earnings_yield=0.05,
            ocf_yield=0.08,
            roe=0.20,
            operating_margin=0.15,
            debt_to_equity=0.5,
            accruals=-0.02,
            revenue_growth=0.10,
            earnings_growth=0.12,
            price=100.0,
            sma_200=90.0,
            volatility=0.30,
            beta=1.1,
        )
        base.update(overrides)
        return score("AAA", **base).notes

    def test_a_negative_ratio_is_not_blamed_on_currency(self) -> None:
        notes = " ".join(self._notes(book_to_market=-0.31))
        assert "negative book equity" in notes
        assert "non-USD filer" not in notes, (
            "negative book equity blamed on a foreign filer sends the reader "
            "to an FX table that is not the problem"
        )

    def test_an_inflated_ratio_is_still_blamed_on_currency(self) -> None:
        """The original attribution must survive: a hugely positive market-cap
        ratio is exactly what a CNY numerator over a USD market cap produces."""
        notes = " ".join(self._notes(book_to_market=95.0))
        assert "non-USD filer" in notes
        assert "negative book equity" not in notes
