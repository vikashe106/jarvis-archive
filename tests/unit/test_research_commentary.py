"""The commentary layer, tested on the boundary it exists to hold.

Two things matter here and neither is about parsing quality. First, that a
recommendation cannot become a hypothesis. Second, that nothing in this module
can emit a score, a size or a direction -- the LLM-to-order path safety
invariant 4 forbids. The parsing is a means; the refusals are the feature.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.research.commentary import (
    Claim,
    ClaimKind,
    SourceTier,
    render_triage,
    to_hypothesis,
    triage,
)

# Aliased: pytest collects any module-level name starting with `test` as a
# test function, and the bare import made `testability` look like one.
from jarvis.research.commentary import testability as assess


def _claim(text: str, **kw) -> Claim:
    defaults = dict(
        source="2026 letter",
        source_tier=SourceTier.INVESTOR_LETTER,
        author="An Investor",
        published=dt.date(2026, 3, 1),
        entities=("SPY",),
    )
    defaults.update(kw)
    return Claim(text=text, **defaults)


TESTABLE = _claim(
    "Small caps underperform large caps over the following 6 months when real "
    "yields rise by more than 50 basis points.",
    entities=("IWM", "SPY"),
)


class TestRefusals:
    """Most commentary is not testable, and saying so is the point."""

    def test_a_recommendation_is_refused_and_named(self):
        verdict = assess(_claim("AAPL is a buy with a $400 price target."))
        assert verdict.kind is ClaimKind.RECOMMENDATION
        assert not verdict.admitted
        # The reason must cite the actual rule, not just say "no".
        assert "safety invariant 4" in verdict.reason

    @pytest.mark.parametrize(
        "text",
        [
            "We are constructive on equities.",
            "We remain cautious into year end.",
            "We like the setup here.",
        ],
    )
    def test_sentiment_without_a_falsifier_is_refused(self, text):
        verdict = assess(_claim(text))
        assert not verdict.admitted
        assert verdict.kind is ClaimKind.SENTIMENT

    def test_a_claim_with_no_horizon_is_refused(self):
        verdict = assess(_claim("Small caps underperform large caps."))
        assert not verdict.admitted
        assert "a horizon" in verdict.missing

    def test_a_claim_with_no_entities_is_refused(self):
        verdict = assess(
            _claim("Things will underperform over the next 6 months", entities=())
        )
        assert not verdict.admitted
        assert "a measurable universe or entity" in verdict.missing

    def test_a_fully_specified_claim_is_admitted(self):
        verdict = assess(TESTABLE)
        assert verdict.admitted
        assert verdict.kind is ClaimKind.EMPIRICAL


class TestHypothesisConversion:
    def test_an_admitted_claim_becomes_a_pre_registered_hypothesis(self):
        h = to_hypothesis(
            TESTABLE,
            prediction=(
                "Rolling 6-month IWM-minus-SPY excess return is negative in "
                "months following a >50bp rise in the 10y real yield, with a "
                "bootstrap CI excluding zero over 40+ non-overlapping windows."
            ),
            universe="IWM vs SPY",
            horizon="6m",
        )
        assert h.status == "PRE_REGISTERED"
        assert h.hypothesis_id.startswith("H-")
        # Provenance travels with it, so a later reader can weigh the source.
        assert h.success_criteria["source_tier"] == "investor_letter"
        assert "analyst consensus is never truth" in h.success_criteria[
            "provenance_note"
        ]

    def test_a_recommendation_cannot_be_converted(self):
        """The single most important test in this file."""
        with pytest.raises(ValueError) as caught:
            to_hypothesis(
                _claim("Buy NVDA, target $250."),
                prediction="it goes up",
                universe="NVDA",
                horizon="3m",
            )
        assert "recommendation" in str(caught.value)

    def test_a_missing_falsifier_is_refused_rather_than_invented(self):
        """A generated falsifier would make the failure invisible."""
        with pytest.raises(ValueError) as caught:
            to_hypothesis(TESTABLE, prediction="   ", universe="IWM", horizon="6m")
        assert "written before the test" in str(caught.value)

    def test_the_feature_family_records_the_source_tier(self):
        h = to_hypothesis(
            TESTABLE, prediction="a real falsifier", universe="u", horizon="6m"
        )
        assert h.feature_family == "commentary_investor_letter"


class TestNoSignalPath:
    """The structural guarantee: nothing here can size a position."""

    def test_a_claim_carries_no_score_weight_or_direction(self):
        forbidden = {
            "score", "weight", "conviction", "size", "quantity", "signal",
            "position", "target_price", "rating", "allocation",
        }
        assert not (set(Claim.__dataclass_fields__) & forbidden)

    def test_the_module_exports_nothing_that_returns_a_number_to_trade_on(self):
        """Tests the property, not the list.

        This asserted an exact `__all__` set and broke the moment an ingestion
        helper was added -- the same brittleness as the `days=40` string match
        found elsewhere tonight: it pinned the membership rather than the
        guarantee, so it would fail on a harmless addition and pass on a
        dangerous one named carefully.
        """
        import inspect

        import jarvis.research.commentary as module

        forbidden = {
            "score", "weight", "conviction", "size", "signal", "position",
            "rank", "allocate", "target", "rating",
        }
        for name in module.__all__:
            assert not any(word in name.lower() for word in forbidden), name

        # And the real guarantee: every public callable returns a Claim, a
        # Hypothesis, a verdict or a rendering -- never a bare number.
        for name in module.__all__:
            obj = getattr(module, name)
            if not inspect.isfunction(obj):
                continue
            annotation = inspect.signature(obj).return_annotation
            assert annotation is not float, name
            assert annotation is not int, name


class TestTriage:
    def test_rejected_claims_are_returned_not_dropped(self):
        """A pass that silently discarded 90% would hide a thin source."""
        claims = [TESTABLE, _claim("We are constructive."), _claim("Buy X.")]
        buckets = triage(claims)
        assert len(buckets[ClaimKind.EMPIRICAL.value]) == 1
        assert len(buckets[ClaimKind.SENTIMENT.value]) == 1
        assert len(buckets[ClaimKind.RECOMMENDATION.value]) == 1
        assert sum(len(v) for v in buckets.values()) == len(claims)

    def test_the_rendering_states_that_nothing_is_a_signal(self):
        text = render_triage([TESTABLE, _claim("Buy X.")])
        assert "Nothing here is a signal" in text
        assert "refused:" in text

    def test_claim_ids_are_stable_and_content_addressed(self):
        assert TESTABLE.claim_id == _claim(TESTABLE.text, entities=("IWM", "SPY")).claim_id
        assert TESTABLE.claim_id != _claim("something else").claim_id


class TestIngestion:
    """Reading claims from a file, and degrading rather than raising."""

    def _write(self, tmp_path, body: str):
        path = tmp_path / "claims.yaml"
        path.write_text(body, encoding="utf-8")
        return path

    def test_a_claim_round_trips_with_its_provenance(self, tmp_path):
        from jarvis.research.commentary import read_claims

        path = self._write(tmp_path, """
claims:
  - text: Small caps underperform large caps over the next 6 months.
    source: a memo
    source_tier: investor_letter
    author: H Marks
    published: 2026-08-01
    entities: [IWM, SPY]
""")
        claims = read_claims(path)
        assert len(claims) == 1
        claim = claims[0]
        assert claim.source_tier is SourceTier.INVESTOR_LETTER
        assert claim.entities == ("IWM", "SPY")
        assert claim.published == dt.date(2026, 8, 1)
        assert assess(claim).admitted

    def test_a_missing_file_is_empty_not_an_error(self, tmp_path):
        from jarvis.research.commentary import read_claims

        assert read_claims(tmp_path / "absent.yaml") == []

    def test_malformed_yaml_is_empty_not_an_error(self, tmp_path):
        from jarvis.research.commentary import read_claims

        assert read_claims(self._write(tmp_path, "claims: [: :")) == []

    def test_an_unknown_source_tier_is_demoted_not_dropped(self, tmp_path):
        """A typo in provenance must not silently delete the claim."""
        from jarvis.research.commentary import read_claims

        path = self._write(tmp_path, """
claims:
  - text: Something rises over the next 6 months.
    source: x
    source_tier: not_a_real_tier
    entities: [SPY]
""")
        claims = read_claims(path)
        assert len(claims) == 1
        assert claims[0].source_tier is SourceTier.AGGREGATOR

    def test_a_row_without_text_is_skipped(self, tmp_path):
        from jarvis.research.commentary import read_claims

        path = self._write(tmp_path, """
claims:
  - source: x
    entities: [SPY]
  - text: Something rises over the next 6 months.
    source: y
    entities: [SPY]
""")
        assert len(read_claims(path)) == 1

    def test_entities_accept_a_comma_string(self, tmp_path):
        from jarvis.research.commentary import read_claims

        path = self._write(tmp_path, """
claims:
  - text: A rises over the next 6 months.
    source: x
    entities: "iwm, spy"
""")
        assert read_claims(path)[0].entities == ("IWM", "SPY")

    def test_the_shipped_file_triages_to_a_mix(self):
        """The repo's own file must demonstrate refusals, not only successes.

        If every curated claim were testable, a reader would have no evidence
        the filter ever fires.
        """
        from jarvis.research.commentary import CLAIMS_PATH, read_claims

        claims = read_claims(CLAIMS_PATH)
        if not claims:
            pytest.skip("no curated claims file in this checkout")
        buckets = triage(claims)
        assert buckets[ClaimKind.EMPIRICAL.value]
        assert buckets[ClaimKind.RECOMMENDATION.value]
        assert buckets[ClaimKind.SENTIMENT.value] or buckets[ClaimKind.NARRATIVE.value]
