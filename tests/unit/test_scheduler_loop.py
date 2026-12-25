

class TestNonStringDetail:
    """A job returning the wrong type must not take down the tick.

    earnings_calendar returned a dict where every other job returned a string.
    The result printer sliced it -- `detail[:110]` raises KeyError on a dict --
    inside the callback that also persists state. So the run was never recorded
    AND the tick aborted, taking every job registered after it. Both
    earnings_calendar and apex_snapshot showed 0 runs and 0 failures for a
    fortnight as a result.
    """

    def test_a_dict_detail_is_coerced_rather_than_crashing(self):
        from jarvis.core.clock import utc_now
        from jarvis.scheduler.loop import JobStatus, ScheduledJob

        job = ScheduledJob(
            "dicty", 0.0, lambda: {"ok": True, "symbols": 42},
            market_hours_only=False,
        )
        result = job.execute(utc_now())

        assert result.status is JobStatus.OK
        assert isinstance(result.detail, str)
        # The operation that actually broke.
        assert result.detail[:110]
        assert "42" in result.detail

    def test_a_none_detail_is_empty_not_the_string_none(self):
        from jarvis.core.clock import utc_now
        from jarvis.scheduler.loop import ScheduledJob

        job = ScheduledJob("nony", 0.0, lambda: None, market_hours_only=False)
        assert job.execute(utc_now()).detail == ""

    def test_a_string_detail_is_untouched(self):
        from jarvis.core.clock import utc_now
        from jarvis.scheduler.loop import ScheduledJob

        job = ScheduledJob(
            "stringy", 0.0, lambda: "12 symbols", market_hours_only=False
        )
        assert job.execute(utc_now()).detail == "12 symbols"
