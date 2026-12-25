"""The unattended scan and its notification channels.

This code runs every thirty minutes with nobody watching, so the tests are
mostly about restraint rather than about function: that a cold start does not
alert, that a data-pipeline fill does not read as a market move, that a provider
outage cannot generate sell alerts, and that an unreachable notification host
cannot take down the scan that produced the content.

A scan that is wrong is recoverable. A scan that cries wolf for a week is not,
because by then nobody reads it.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from jarvis.apex.conviction import score
from jarvis.apex.notify import configured_channels, send_email, send_ntfy
from jarvis.apex.scan import (
    Candidate,
    ScanState,
    diff_against,
    rank,
    score_row,
    scoring_fingerprint,
)

GOOD = {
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


def scored(*symbols: str):
    return [score(s, **GOOD) for s in symbols]


class TestRank:
    def test_orders_by_conviction_descending(self) -> None:
        low = dict(GOOD, roe=0.02, operating_margin=0.01, earnings_yield=0.005)
        results = [score("HI", **GOOD), score("LO", **low)]
        ranked, _ = rank(results, floor=0.0)
        assert [c.symbol for c in ranked] == ["HI", "LO"]

    def test_floor_excludes_weak_names(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.99)
        assert ranked == []

    def test_unscored_names_are_reported_not_ranked(self) -> None:
        results = [*scored("AAA"), score("THIN", earnings_yield=0.05)]
        ranked, unscored = rank(results, floor=0.0)
        assert "THIN" not in [c.symbol for c in ranked]
        assert unscored == ["THIN"]

    def test_scan_floor_is_stricter_than_the_sizing_floor(self) -> None:
        """Interrupting someone in a lecture should clear a higher bar than
        'would I hold this'."""
        import inspect

        from jarvis.apex.sizing import SizingPolicy

        default = inspect.signature(rank).parameters["floor"].default
        assert default > SizingPolicy().min_conviction


class TestColdStart:
    def test_does_not_alert(self) -> None:
        """With no previous state every name is unseen, and alerting would be
        the whole ranked list dressed as news."""
        ranked, _ = rank(scored("AAA", "BBB"), floor=0.0)
        result = diff_against(ScanState(as_of="", conviction={}), ranked)
        assert result.cold_start
        assert not result.worth_sending
        assert result.new_candidates == []

    def test_still_shows_the_names_in_the_digest(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.0)
        result = diff_against(ScanState(as_of="", conviction={}), ranked)
        assert "AAA" in result.digest()
        assert any("cold start" in n for n in result.notes)

    def test_a_break_still_alerts_on_a_cold_start(self) -> None:
        """No previous state is no reason to sit on a position falling apart."""
        ranked, _ = rank(scored("AAA"), floor=0.0)
        result = diff_against(
            ScanState(as_of="", conviction={}), ranked, held={"VST": 0.05}
        )
        assert result.cold_start
        assert result.worth_sending


class TestTransitions:
    def test_crossing_the_floor_is_a_new_candidate(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.55)
        result = diff_against(
            ScanState(
                as_of="x", conviction={"AAA": 0.30}, fingerprint=scoring_fingerprint()
            ),
            ranked,
            floor=0.55,
        )
        assert [c.symbol for c in result.new_candidates] == ["AAA"]

    def test_a_name_already_above_the_floor_is_not_re_reported(self) -> None:
        """The property that stops the digest being the same ten names all day."""
        ranked, _ = rank(scored("AAA"), floor=0.55)
        result = diff_against(
            ScanState(
                as_of="x", conviction={"AAA": 0.80}, fingerprint=scoring_fingerprint()
            ),
            ranked,
            floor=0.55,
        )
        assert result.new_candidates == []
        assert not result.worth_sending

    def test_a_first_sighting_is_not_a_transition(self) -> None:
        """A name whose fundamentals just landed has no previous reading to have
        moved, so it cannot be reported as having moved."""
        ranked, _ = rank(scored("AAA", "NEW"), floor=0.55)
        result = diff_against(
            ScanState(
                as_of="x", conviction={"AAA": 0.80}, fingerprint=scoring_fingerprint()
            ),
            ranked,
            floor=0.55,
        )
        assert "NEW" in result.newly_covered
        assert "NEW" not in [c.symbol for c in result.new_candidates]

    def test_the_digest_labels_a_first_sighting_honestly(self) -> None:
        ranked, _ = rank(scored("AAA", "NEW"), floor=0.55)
        result = diff_against(
            ScanState(
                as_of="x", conviction={"AAA": 0.80}, fingerprint=scoring_fingerprint()
            ),
            ranked,
            floor=0.55,
        )
        assert "cannot tell which" in result.digest()


class TestThesisBreaks:
    def test_broken_holding_is_surfaced(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.0)
        result = diff_against(
            ScanState(
                as_of="x", conviction={"AAA": 0.8}, fingerprint=scoring_fingerprint()
            ),
            ranked,
            held={"VST": 0.10},
        )
        assert [s for s, _ in result.broken] == ["VST"]
        assert result.worth_sending

    def test_a_data_outage_does_not_generate_sell_alerts(self) -> None:
        """The failure that matters: a provider going down must not produce a
        break on every holding at once."""
        ranked, _ = rank(scored("AAA"), floor=0.0)
        result = diff_against(
            ScanState(
                as_of="x", conviction={"AAA": 0.8}, fingerprint=scoring_fingerprint()
            ),
            ranked,
            held={"VOO": None, "VST": None, "RKLB": None, "S": None},
        )
        assert result.broken == []


class TestScanState:
    def test_missing_file_is_an_empty_state_not_a_crash(self, tmp_path) -> None:
        assert ScanState.load(tmp_path / "nope.json").conviction == {}

    def test_corrupt_file_is_an_empty_state_not_a_crash(self, tmp_path) -> None:
        """A scheduled task that dies at 3am is noticed a week later."""
        path = tmp_path / "state.json"
        path.write_text("{not json at all", encoding="utf-8")
        assert ScanState.load(path).conviction == {}

    def test_round_trips(self, tmp_path) -> None:
        path = tmp_path / "nested" / "state.json"
        ScanState(as_of="2026-09-17", conviction={"AAA": 0.71}).save(path)
        assert ScanState.load(path).conviction == {"AAA": 0.71}


class TestScoreRow:
    def test_maps_panel_columns_to_the_scorecard(self) -> None:
        row = {
            "earnings_yield": 0.05,
            "operating_cash_flow_yield": 0.08,
            "return_on_equity": 0.2,
            "operating_margin": 0.15,
            "debt_to_equity": 0.5,
            "revenue_growth": 0.1,
            "earnings_growth": 0.1,
            "price": 100.0,
            "sma_200": 90.0,
            "volatility": 0.3,
            "beta": 1.0,
        }
        assert score_row("X", row).scored

    def test_an_empty_row_is_unscored_not_an_error(self) -> None:
        assert not score_row("X", {}).scored


class TestNotify:
    """Configuration comes from Settings, not os.environ, and that was a bug.

    `.env` is loaded by pydantic into the Settings object and is NOT exported
    into the process environment. Reading os.environ directly meant the
    scheduler saw no channels while `.env` was fully populated -- the scan would
    have run every thirty minutes, reported "no channels configured", and stayed
    silent indefinitely in a way indistinguishable from deliberate quiet mode.

    These stub Settings rather than setting environment variables, so the tests
    do not depend on what happens to be in the operator's real `.env`.
    """

    def stub(self, monkeypatch, **overrides):
        from pydantic import SecretStr

        import jarvis.apex.notify as notify

        defaults = {
            "apex_ntfy_topic": None,
            "apex_ntfy_server": "https://ntfy.sh",
            "apex_email_to": None,
            "apex_email_from": None,
            "apex_smtp_host": "smtp.gmail.com",
            "apex_smtp_port": 587,
            "apex_smtp_password": None,
        }
        defaults.update(overrides)
        for key in ("apex_ntfy_topic", "apex_smtp_password"):
            if isinstance(defaults[key], str):
                defaults[key] = SecretStr(defaults[key])
        stub = SimpleNamespace(**defaults)
        monkeypatch.setattr(notify, "get_settings", lambda: stub)
        return stub

    def test_unconfigured_is_a_skip_not_an_exception(self, monkeypatch) -> None:
        """This runs inside a scheduled task. A notification failure must never
        take down the scan that produced the content."""
        self.stub(monkeypatch)
        assert configured_channels() == []
        assert send_ntfy("t", "b").sent is False
        assert send_email("t", "b").sent is False

    def test_reports_which_channels_are_live_without_echoing_them(
        self, monkeypatch
    ) -> None:
        """Invariant 11: this is logged every run, so it may name no value."""
        self.stub(
            monkeypatch,
            apex_ntfy_topic="a-secret-topic-name",
            apex_email_to="someone@example.com",
            apex_smtp_password="hunter2",
        )
        channels = configured_channels()
        assert channels == ["ntfy", "email"]
        rendered = " ".join(channels)
        assert "a-secret-topic-name" not in rendered
        assert "hunter2" not in rendered

    def test_an_empty_string_is_not_a_credential(self, monkeypatch) -> None:
        """Pydantic turns `APEX_SMTP_PASSWORD=` with nothing after it into
        SecretStr(""), which is not None. Email would look configured right up
        until authentication failed."""
        self.stub(
            monkeypatch,
            apex_ntfy_topic="   ",
            apex_email_to="someone@example.com",
            apex_smtp_password="",
        )
        assert configured_channels() == []
        assert send_ntfy("t", "b").sent is False

    def test_unreachable_host_is_caught(self, monkeypatch) -> None:
        """Simulated rather than attempted. `tests/conftest.py` blocks sockets
        suite-wide with a bare AssertionError precisely so that a test cannot
        swallow a real network call, and `send_ntfy` deliberately does not catch
        AssertionError -- catching it would defeat that guard."""
        import urllib.error

        def explode(*_args, **_kwargs):
            raise urllib.error.URLError("unreachable")

        self.stub(monkeypatch, apex_ntfy_topic="t")
        monkeypatch.setattr("urllib.request.urlopen", explode)
        result = send_ntfy("title", "body")
        assert result.sent is False
        assert result.detail == "URLError"

    def test_network_guard_is_not_swallowed(self, monkeypatch) -> None:
        """The inverse, and the more important direction: the suite's own
        socket guard must still propagate out of this module."""

        def guard(*_args, **_kwargs):
            raise AssertionError("network access attempted in a test")

        self.stub(monkeypatch, apex_ntfy_topic="t")
        monkeypatch.setattr("urllib.request.urlopen", guard)
        with pytest.raises(AssertionError, match="network access"):
            send_ntfy("title", "body")


class TestDigest:
    def test_always_carries_the_caveat(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.0)
        result = diff_against(
            ScanState(
                as_of="x", conviction={"AAA": 0.1}, fingerprint=scoring_fingerprint()
            ),
            ranked,
        )
        assert "NOT a calibrated expected return" in result.digest()

    def test_reports_coverage_rather_than_implying_the_whole_universe(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.0)
        result = diff_against(
            ScanState(as_of="x", conviction={}, fingerprint=scoring_fingerprint()), ranked
        )
        result.universe_size = 3618
        result.scored_count = 985
        assert "985 of 3618" in result.digest()

    def test_candidate_is_frozen(self) -> None:
        """A candidate is written to the state file and compared against the
        next run; a mutable one could be edited between those two moments."""
        assert Candidate("A", 0.5, 0.9).symbol == "A"
        with pytest.raises(dataclasses.FrozenInstanceError):
            Candidate("A", 0.5, 0.9).conviction = 0.6


class TestScoringFingerprint:
    """A baseline scored by a different scorecard is not a baseline.

    Adding coverage shrinkage moved all 25 tracked names at once. Without this,
    the next scheduled run would have alerted on every one of them as though the
    market had done something.
    """

    def test_a_changed_scorecard_resets_the_baseline(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.0)
        stale = ScanState(
            as_of="x", conviction={"AAA": 0.10}, fingerprint="not-the-current-one"
        )
        result = diff_against(stale, ranked, floor=0.0)
        assert result.new_candidates == []
        assert any("scorecard changed" in n for n in result.notes)

    def test_a_matching_fingerprint_still_reports_transitions(self) -> None:
        ranked, _ = rank(scored("AAA"), floor=0.55)
        fresh = ScanState(
            as_of="x", conviction={"AAA": 0.10}, fingerprint=scoring_fingerprint()
        )
        result = diff_against(fresh, ranked, floor=0.55)
        assert [c.symbol for c in result.new_candidates] == ["AAA"]

    def test_the_fingerprint_is_stable_across_calls(self) -> None:
        assert scoring_fingerprint() == scoring_fingerprint()

    def test_it_covers_input_admission_not_just_the_arithmetic(self, monkeypatch) -> None:
        """Wiring beta into crowding changed every score without touching a
        weight or a threshold. A fingerprint over the arithmetic alone would not
        have moved, and the next scan would have reported the whole shortlist as
        news -- walking straight past the check built to stop exactly that."""
        import jarvis.apex.datafeed as datafeed

        before = scoring_fingerprint()
        monkeypatch.setattr(datafeed, "MIN_BETA_R2", 0.20)
        assert scoring_fingerprint() != before

    def test_it_covers_the_plausibility_bands(self, monkeypatch) -> None:
        """Widening a band changes which ratios survive, so it changes scores."""
        import jarvis.apex.conviction as conviction

        before = scoring_fingerprint()
        widened = dict(conviction.PLAUSIBLE, earnings_yield=(-1.0, 9.0))
        monkeypatch.setattr(conviction, "PLAUSIBLE", widened)
        assert scoring_fingerprint() != before

    def test_state_round_trips_the_fingerprint(self, tmp_path) -> None:
        path = tmp_path / "state.json"
        ScanState(as_of="t", conviction={"A": 0.8}, fingerprint="abc123").save(path)
        assert ScanState.load(path).fingerprint == "abc123"

    def test_a_cold_start_is_not_treated_as_a_scorecard_change(self) -> None:
        """Empty state is a cold start, which already has its own handling."""
        ranked, _ = rank(scored("AAA"), floor=0.0)
        result = diff_against(ScanState(as_of="", conviction={}), ranked, floor=0.0)
        assert result.cold_start
        assert not any("scorecard changed" in n for n in result.notes)


class TestStateRoundTripFeedsTheDiff:
    """The transition tests above hand-build a previous state. This class makes
    the previous state the way production makes it -- by saving a scan -- which
    is the only way the two halves are shown to fit together.

    They did not. `save_state` persisted only `ranked`, every member of which is
    at or above the floor by construction, while `new_candidates` asks for a
    previous reading BELOW the floor. The intersection is empty, so the digest's
    "NEW above the floor" section could never render, and every genuine crossing
    was reported under "UNSEEN, first reading -- this cannot tell which".
    """

    def _result(self, previous, ranked, floor, **kw):
        return diff_against(previous, ranked, floor=floor, **kw)

    def test_a_saved_scan_remembers_names_below_the_floor(self, tmp_path) -> None:
        """The regression proper. A below-floor name must survive the round trip
        or nothing downstream can ever see it rise."""
        path = tmp_path / "state.json"
        ranked, _ = rank(scored("AAA"), floor=0.55)
        first = self._result(
            ScanState(as_of="", conviction={}), ranked, 0.55,
            scored={"AAA": 0.80, "LOW": 0.30},
        )
        first.save_state(path)

        assert "LOW" in ScanState.load(path).conviction, (
            "a name scored below the floor was dropped from the state, so its "
            "later rise cannot be recognised as a transition"
        )

    def test_a_round_tripped_state_detects_a_real_crossing(self, tmp_path) -> None:
        path = tmp_path / "state.json"
        seed = self._result(
            ScanState(as_of="", conviction={}),
            [],
            0.55,
            scored={"AAA": 0.30},
        )
        seed.save_state(path)

        ranked, _ = rank(scored("AAA"), floor=0.55)
        second = self._result(ScanState.load(path), ranked, 0.55, scored={"AAA": 0.80})
        assert [c.symbol for c in second.new_candidates] == ["AAA"]
        assert "AAA" not in second.newly_covered


class TestAlertHysteresis:
    """A name parked on the floor must not re-alert every time it wobbles.

    Measured on 90 trading days of real prices with fundamentals held fixed:
    26 names crossed the floor, 24 of them more than once, 156 crossings in
    total. BCRX crossed 18 times without its conviction ever leaving
    0.693-0.750. The names that crossed most were the ones that had moved
    least, because crossing counts oscillation, not travel.
    """

    def _cycle(self, path, series, floor=0.55):
        """Walk a conviction path through save/load, collecting alert symbols."""
        fired = []
        state = ScanState(as_of="", conviction={})
        for value in series:
            ranked, _ = rank([score("AAA", **{**GOOD, "earnings_yield": 0.05})], floor=floor)
            ranked = [dataclasses.replace(ranked[0], conviction=value)] if value >= floor else []
            result = diff_against(state, ranked, floor=floor, scored={"AAA": value})
            fired.append([c.symbol for c in result.new_candidates])
            result.save_state(path)
            state = ScanState.load(path)
        return fired

    def test_a_wobble_across_the_floor_alerts_once(self, tmp_path) -> None:
        path = tmp_path / "state.json"
        # Oscillation ACROSS the floor, which is the case the replay found and
        # the only one the latch alone can catch: a previous reading below the
        # floor is available every single time, so the previous-reading test
        # passes on every rise and would announce all three.
        fired = self._cycle(path, [0.50, 0.58, 0.54, 0.58, 0.54, 0.58])
        assert sum(len(f) for f in fired) == 1, f"expected one alert, got {fired}"

    def test_a_name_that_travels_still_alerts_again(self, tmp_path) -> None:
        """The band must not silence a name that genuinely left and returned."""
        path = tmp_path / "state.json"
        # 0.40 is below the lower edge (0.53), so the latch re-arms and the
        # return is announced. That is the property that keeps the band honest.
        fired = self._cycle(path, [0.50, 0.62, 0.40, 0.62])
        assert sum(len(f) for f in fired) == 2, f"expected two alerts, got {fired}"


def test_alert_band_is_derived_not_preferred() -> None:
    """0.02 is the widest band that suppressed every narrow-range flapper in the
    90-day replay while preserving both genuine travellers (DEC, travel 0.174,
    and HG, travel 0.140). At 0.03 HG goes silent, which is signal lost."""
    from jarvis.apex.scan import ALERT_BAND

    assert 0.0 < ALERT_BAND < 0.03


class TestSectorMix:
    """Reporting how concentrated the shortlist is.

    A quality floor selects on a characteristic and characteristics cluster in
    sectors, so a shortlist is routinely less diversified than its length
    implies. Measured on 2026-09-19: Energy was 8 of 25, 32% of the shortlist
    against 5.0% of the scored universe.

    These tests are mostly about the cases where it must say NOTHING, because a
    concentration claim made from an unsupported base rate is worse than
    silence -- it reads as reassurance.
    """

    def _result(self, symbols, universe, monkeypatch, sectors):
        import jarvis.apex.sizing as sizing

        monkeypatch.setattr(sizing, "load_sectors", lambda *a, **k: sectors)
        ranked, _ = rank(scored(*symbols), floor=0.55)
        return diff_against(
            ScanState(as_of="", conviction={}),
            ranked,
            floor=0.55,
            scored=universe,
        )

    def test_no_sector_file_is_silence_not_a_guess(self, monkeypatch) -> None:
        result = self._result(["AAA"], {f"S{i}": 0.1 for i in range(50)}, monkeypatch, {})
        assert result.sector_mix() == []

    def test_a_universe_no_wider_than_the_shortlist_is_silence(
        self, monkeypatch
    ) -> None:
        """Every enrichment would be 1.0x, which is not a finding. This is the
        state an older caller leaves behind when it persists only `ranked`."""
        sectors = {"AAA": ("Energy", "1311"), "BBB": ("Energy", "1311")}
        result = self._result(
            ["AAA", "BBB"], {"AAA": 0.8, "BBB": 0.8}, monkeypatch, sectors
        )
        assert result.sector_mix() == []

    def test_reports_share_and_enrichment(self, monkeypatch) -> None:
        sectors = {"AAA": ("Energy", "1311"), "BBB": ("Energy", "1311")}
        # 98 non-energy names in the universe, so Energy is 2% of it.
        universe = {"AAA": 0.8, "BBB": 0.8}
        universe.update({f"T{i}": 0.1 for i in range(98)})
        sectors.update({f"T{i}": ("Technology", "7372") for i in range(98)})

        lines = self._result(["AAA", "BBB"], universe, monkeypatch, sectors).sector_mix()
        assert lines, "a supported base rate must produce a line"
        assert "Energy 2 (100%" in lines[0]
        assert "50.0x base" in lines[0]
        assert any("shorter than it looks" in line for line in lines)

    def test_an_unclassified_name_joins_no_bucket(self, monkeypatch) -> None:
        """Pooling unknowns into a catch-all makes a concentration warning fire
        for a bucket that is not a sector, which teaches the reader to ignore
        it. `load_sectors` documents the same rule."""
        sectors = {"AAA": ("Energy", "1311")}
        universe = {"AAA": 0.8, "BBB": 0.8}
        universe.update({f"T{i}": 0.1 for i in range(98)})
        sectors.update({f"T{i}": ("Technology", "7372") for i in range(98)})

        lines = self._result(["AAA", "BBB"], universe, monkeypatch, sectors).sector_mix()
        assert "Energy 1 (100%" in lines[0], "BBB has no sector and must not be counted"

    def test_a_broken_sector_file_cannot_take_down_the_digest(
        self, monkeypatch
    ) -> None:
        import jarvis.apex.sizing as sizing

        def boom(*a, **k):
            raise OSError("reference file is a directory")

        monkeypatch.setattr(sizing, "load_sectors", boom)
        ranked, _ = rank(scored("AAA"), floor=0.55)
        result = diff_against(
            ScanState(as_of="", conviction={}), ranked, floor=0.55,
            scored={f"S{i}": 0.1 for i in range(50)},
        )
        assert result.sector_mix() == []
        assert "APEX scan" in result.digest()


class TestPositionLines:
    """The operator's own holdings, reported and never alerted on.

    The live book on 2026-09-19 scored S 0.40, RKLB 0.37 and VST 0.44: all well
    above the 0.30 exit floor and all far below the 0.72 entry floor. The scan
    would not open any of them today and has no basis to close them either.
    Before this, the digest said nothing about a held name until it broke at
    0.30, so a drift from 0.70 to 0.35 was invisible -- and "before it gets too
    significant" was the actual request.
    """

    def _result(self, held, previous_conviction=None):
        ranked, _ = rank(scored("AAA"), floor=0.55)
        state = ScanState(
            as_of="x",
            conviction=previous_conviction or {},
            fingerprint=scoring_fingerprint(),
        )
        return diff_against(state, ranked, floor=0.55, held=held)

    def test_positions_never_make_a_run_worth_sending(self) -> None:
        """Otherwise the digest pushes every thirty minutes forever."""
        result = self._result({"VST": 0.44, "RKLB": 0.37})
        assert result.positions
        assert not result.worth_sending

    def test_drift_is_shown_against_the_previous_reading(self) -> None:
        result = self._result({"VST": 0.44}, {"VST": 0.52, "AAA": 0.9})
        line = next(l for l in result.position_lines() if "VST" in l)
        assert "0.44" in line and "was 0.52" in line and "-0.08" in line

    def test_an_unchanged_reading_says_so_rather_than_showing_zero(self) -> None:
        result = self._result({"VST": 0.44}, {"VST": 0.44, "AAA": 0.9})
        line = next(l for l in result.position_lines() if "VST" in l)
        assert "unchanged" in line

    def test_a_first_reading_is_not_rendered_as_a_drift_of_zero(self) -> None:
        """Claiming a held name has not moved when there is nothing to compare
        against is a different statement from having no baseline."""
        result = self._result({"VST": 0.44}, {"AAA": 0.9})
        line = next(l for l in result.position_lines() if "VST" in l)
        assert "no previous reading" in line
        assert "unchanged" not in line

    def test_an_unscored_holding_shows_no_number_and_no_break(self) -> None:
        """VOO has no filings. It must not read as a deterioration."""
        result = self._result({"VOO": None}, {"AAA": 0.9})
        line = next(l for l in result.position_lines() if "VOO" in l)
        assert "unscored" in line
        assert result.broken == []

    def test_a_holding_below_the_entry_floor_is_marked(self) -> None:
        result = self._result({"VST": 0.44}, {"AAA": 0.9})
        assert any("below the entry floor" in l for l in result.position_lines())

    def test_no_holdings_is_silence(self) -> None:
        assert self._result({}).position_lines() == []


class TestSendAllCarriesTheContent:
    """What reaches the phone has to be actionable on the phone.

    ntfy used to receive only the summary -- "2 new, 0 broken; top NMM at
    0.83" -- which names neither new candidate, gives no reason for a break and
    shows no position drift. Acting on it required a computer, which defeats a
    push sent to someone in class. The full body went to email alone, and email
    has been inert for want of an app password since the day it was written, so
    in practice the operator received a count and one ticker.

    The measured digest is ~1.1KB against ntfy's 4KB body limit, so the split
    was never a platform constraint.
    """

    def _capture(self, monkeypatch):
        seen = {}

        def fake_ntfy(title, body, **kw):
            seen["title"], seen["body"] = title, body
            return SimpleNamespace(channel="ntfy", sent=True, detail="")

        def fake_email(title, body, **kw):
            seen["email_body"] = body
            return SimpleNamespace(channel="email", sent=False, detail="skipped")

        import jarvis.apex.notify as notify

        monkeypatch.setattr(notify, "send_ntfy", fake_ntfy)
        monkeypatch.setattr(notify, "send_email", fake_email)
        return seen

    def test_the_push_names_the_candidates_not_just_a_count(self, monkeypatch) -> None:
        from jarvis.apex.notify import send_all

        seen = self._capture(monkeypatch)
        send_all("APEX scan", "NEW above the floor:\n  XYZ 0.81", summary="1 new")
        assert "XYZ" in seen["body"], "the push must name the candidate"
        assert seen["body"].startswith("1 new"), "summary leads, for the preview"

    def test_email_still_receives_the_untrimmed_body(self, monkeypatch) -> None:
        from jarvis.apex.notify import send_all

        seen = self._capture(monkeypatch)
        body = "x" * 9000
        send_all("t", body, summary="s")
        assert seen["email_body"] == body

    def test_an_oversized_digest_is_trimmed_not_rejected(self, monkeypatch) -> None:
        from jarvis.apex.notify import NTFY_BODY_LIMIT, send_all

        seen = self._capture(monkeypatch)
        send_all("t", "y" * 9000, summary="s")
        assert len(seen["body"].encode("utf-8")) <= NTFY_BODY_LIMIT + 64
        assert "trimmed" in seen["body"]

    def test_trimming_counts_bytes_not_characters(self, monkeypatch) -> None:
        """A multi-byte character counted as one would let the POST exceed the
        limit and be rejected, losing the alert entirely."""
        from jarvis.apex.notify import NTFY_BODY_LIMIT, send_all

        seen = self._capture(monkeypatch)
        send_all("t", "€" * 4000, summary="s")  # euro sign, 3 bytes each
        assert len(seen["body"].encode("utf-8")) <= NTFY_BODY_LIMIT + 64

    def test_no_summary_sends_the_body_alone(self, monkeypatch) -> None:
        from jarvis.apex.notify import send_all

        seen = self._capture(monkeypatch)
        send_all("t", "the body")
        assert seen["body"] == "the body"
