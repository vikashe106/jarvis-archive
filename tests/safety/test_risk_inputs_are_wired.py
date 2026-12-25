"""Every risk input the gate accepts must actually be supplied.

Twice now a limit has been written, tested, and shipped without anything
feeding it: `block_entry_hours_before_earnings` sat in risk_policy.yaml from
the first commit with no reader, and once it had one, `DecisionEngine` still
called `evaluate_entry` without passing an earnings time -- so the check ran
on `None` every time and refused nothing.

That failure is invisible from either side. The policy file looks enforced, the
risk manager's tests pass because they call the gate directly, and the engine's
tests pass because a `None` input is a legal no-op. Only the seam between them
is wrong.

So the seam gets its own test. This reads the actual call in `DecisionEngine`
and asserts that every keyword-only risk input on `RiskManager.evaluate_entry`
is passed by it. A new parameter added to the gate and forgotten at the call
site fails here rather than silently never firing.
"""

from __future__ import annotations

import ast
import inspect

from jarvis.execution.engine import DecisionEngine
from jarvis.risk.manager import RiskManager


def _call_keywords(func, attribute: str) -> set[str]:
    """Keyword names passed to `...<attribute>(...)` inside `func`.

    Parsed rather than pattern-matched: a substring search for the parameter
    name would pass on a mention in a comment or docstring, which is exactly
    the kind of false comfort this file exists to remove.
    """
    source = inspect.getsource(func)
    tree = ast.parse(inspect.cleandoc(source))
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        if isinstance(target, ast.Attribute) and target.attr == attribute:
            found |= {kw.arg for kw in node.keywords if kw.arg}
    return found


def _keyword_only(func) -> set[str]:
    return {
        name
        for name, p in inspect.signature(func).parameters.items()
        if p.kind is inspect.Parameter.KEYWORD_ONLY
    }


def test_the_parser_finds_the_call_at_all() -> None:
    """A negative control. If `evaluate_entry` were renamed or the call moved
    behind a helper, every assertion below would pass vacuously."""
    assert _call_keywords(DecisionEngine.evaluate_entry, "evaluate_entry")


# A parameter belongs here only if its absence leaves the check it feeds fully
# working. Each entry carries the fallback that makes that true, and the tests
# below verify the fallback rather than taking this comment's word for it.
# Anything not listed must be passed.
EXEMPT = {
    "signal_sector": (
        "an optional override with nothing to forward: `Signal` carries no "
        "sector field. Its absence does not disable the concentration limit "
        "because UNKNOWN is a real bucket rather than a skip, so unclassified "
        "names are capped together -- tighter than a per-sector cap, never "
        "looser. See test_the_sector_limit_groups_by_sector."
    ),
}


def test_every_risk_input_the_gate_accepts_is_passed_by_the_engine() -> None:
    expected = _keyword_only(RiskManager.evaluate_entry) - set(EXEMPT)
    passed = _call_keywords(DecisionEngine.evaluate_entry, "evaluate_entry")
    missing = expected - passed
    assert not missing, (
        "DecisionEngine.evaluate_entry does not pass "
        f"{sorted(missing)} to RiskManager.evaluate_entry, so "
        "those checks run on their default every time and refuse nothing"
    )


def test_the_exemptions_are_still_real_parameters() -> None:
    """An exemption for a parameter that no longer exists is dead weight that
    would silently start excusing a future parameter of the same name."""
    assert set(EXEMPT) <= _keyword_only(RiskManager.evaluate_entry)


def test_the_sector_limit_groups_by_sector() -> None:
    """Writing the exemption above is what exposed this.

    `sector_of` consulted the fund-mandate map and then stopped, so the sector
    ETFs classified and every ordinary equity landed in one UNKNOWN bucket --
    31.2% of the liquid universe, larger than any real sector. It was
    conservative rather than unsafe, since UNKNOWN is capped like any other
    bucket, but it was the wrong shape: XLE counted as Energy while XOM did
    not, so the same oil exposure ran against two different caps.

    The map to fix it was already on disk and wired to nothing. See
    tests/unit/test_sector_store.py for the classification itself; this asserts
    only that the risk gate reaches it.
    """
    assert RiskManager.sector_of("XLE") == "Energy"
    assert RiskManager.sector_of("XLV") == "Healthcare"
    assert RiskManager.sector_of("AAPL") == "Technology"
    assert RiskManager.sector_of("JPM") == "Financials"


def test_unclassified_names_are_a_bucket_rather_than_a_skip() -> None:
    """The property that makes the gap above conservative instead of a hole.
    If UNKNOWN were skipped, a book could concentrate entirely in the names the
    classifier could not identify -- the population most likely to be unusual.
    """
    import inspect

    source = inspect.getsource(RiskManager.sector_of)
    assert "UNKNOWN" in source
    assert RiskManager.sector_of("SOMETHINGUNLISTED") == "UNKNOWN"


def test_a_declared_sector_still_wins_when_one_is_given() -> None:
    """Otherwise the parameter would be inert and the exemption meaningless."""
    assert RiskManager.sector_of("AAPL", "Utilities") == "Utilities"


def test_the_earnings_time_specifically_reaches_the_gate() -> None:
    """Named explicitly as well as covered generically. This is the one that
    was already wrong once, and a named test says so in the failure output."""
    passed = _call_keywords(DecisionEngine.evaluate_entry, "evaluate_entry")
    assert "next_earnings_at" in passed


def test_the_engine_takes_a_calendar_rather_than_a_bare_timestamp() -> None:
    """Resolving the symbol lookup inside the engine keeps it in one place. A
    caller handed a raw timestamp has to remember to look it up per symbol, and
    the whole point of this file is that such steps get forgotten."""
    assert "earnings_calendar" in _keyword_only(DecisionEngine.evaluate_entry)


def test_no_risk_input_can_be_bypassed_at_the_seam() -> None:
    for func in (DecisionEngine.evaluate_entry, RiskManager.evaluate_entry):
        names = set(inspect.signature(func).parameters)
        assert not names & {"force", "override", "bypass", "skip_risk", "skip_checks"}
