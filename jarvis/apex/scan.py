"""The unattended scan: rank the universe, and say only what changed.

This is the job that runs every half hour while the operator is in a lecture. Its
design is driven less by what it should find than by what it must not do when
nobody is watching it.

**It invokes no language model, and that is a cost decision as much as a safety
one.** Safety invariant 4 already prohibits an LLM output from becoming an
executable order, and the scorecard is deterministic Python so that a scan may
influence a position at all. The second reason is arithmetic: forty-eight runs a
day against a model is a usage bill for work that is a ranking over a parquet
file. A model is worth spending on when the operator wants to act on what this
found, not to find it.

**It reports transitions, not levels.** A scan that mails the top ten every
thirty minutes is mailing the same ten names all day, and the operator stops
reading it by Wednesday -- at which point the one alert that mattered is
indistinguishable from the noise it arrived in. So the digest carries what
CHANGED against the previous scan: names newly clearing the floor, names newly
breaking down, holdings whose thesis has gone. A run with nothing new is
explicitly a silent run.

**Absence of evidence never becomes an alert, in either direction.** A name that
went UNSCORED because a provider failed has not deteriorated, and `thesis_break`
refuses to treat it as one. Equally, a name that appears for the first time
because its fundamentals just landed is flagged as new evidence rather than as a
new opportunity. A data pipeline filling in must not read as the market moving.

**It ranks, and then it stops.** Nothing here sizes a position, places an order,
or writes an exit plan. It produces a list and a digest. The operator approves,
and the sizing layer runs afterwards -- which is the whole point of the operator
having narrowed autonomy to research.

**Coverage is reported on every run, not assumed.** 3,618 names pass the
liquidity screen and roughly 985 have the fundamentals that three of the six
dimensions need; the rest fall below the coverage floor and come back UNSCORED.
A digest that quietly ranked 985 while implying 3,618 would overstate the search
every time it ran.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from jarvis.apex.conviction import ConvictionScore, score
from jarvis.apex.exits import ExitPolicy, thesis_break
from jarvis.apex.filers import load_registry
from jarvis.apex.sharecount import known_mismatch

APEX_STATE_PATH = Path(__file__).resolve().parents[2] / "data/live/apex_scan_state.json"

__all__ = [
    "APEX_STATE_PATH",
    "MAX_SURFACED",
    "SCAN_FLOOR",
    "Candidate",
    "ScanResult",
    "ScanState",
    "diff_against",
    "rank",
]


@dataclass(frozen=True)
class Candidate:
    """One scored name, flattened for ranking and for the state file."""

    symbol: str
    conviction: float
    coverage: float
    missing: list[str] = field(default_factory=list)

    @classmethod
    def from_score(cls, result: ConvictionScore) -> Candidate | None:
        if not result.scored:
            return None
        return cls(
            symbol=result.symbol,
            conviction=result.composite,
            coverage=result.coverage,
            missing=list(result.missing),
        )


def scoring_fingerprint() -> str:
    """A short hash of everything that decides what a conviction number means.

    Borrowed from the strategy-identity rule in `jarvis/core/strategy.py`: any
    material change creates a new version rather than inheriting the old one's
    record. The same logic applies here for a blunter reason.

    A scan reports TRANSITIONS -- names that crossed the floor since last time.
    That comparison is only meaningful if both readings came from the same
    scorecard. When the weights, the floor, or the shrinkage change, every name
    moves at once, and a diff against the old baseline would report the whole
    shortlist as news. It happened: adding coverage shrinkage moved all 25
    tracked names, and without this the next run would have alerted on every one
    of them as though the market had done something.

    So the fingerprint is stored with the state, and a mismatch resets the
    baseline and says so rather than manufacturing transitions out of an edit.

    **It covers the admission rules as well as the weights, and that gap was
    real.** Wiring beta into the crowding dimension changed every name's score
    without touching a single weight or threshold in `conviction.py`. The
    fingerprint would not have moved and the next scan would have reported the
    whole shortlist as news -- the exact failure this function exists to
    prevent, walking straight past it. Anything that decides which inputs reach
    a dimension belongs here, not only the arithmetic applied afterwards.
    """
    from jarvis.apex.conviction import (
        MIN_COVERAGE,
        NEUTRAL,
        PLAUSIBLE,
        SOLVENCY_FLOOR,
        DimensionWeights,
    )
    from jarvis.apex.datafeed import MIN_BETA_R2

    material = (
        tuple(sorted(DimensionWeights().as_dict().items())),
        MIN_COVERAGE,
        SOLVENCY_FLOOR,
        NEUTRAL,
        SCAN_FLOOR,
        MIN_BETA_R2,
        tuple(sorted((k, v) for k, v in PLAUSIBLE.items())),
    )
    return hashlib.sha256(repr(material).encode("utf-8")).hexdigest()[:12]


@dataclass
class ScanState:
    """What the previous run saw, so this one can report the difference.

    Persisted as plain JSON rather than pickled: this file is read by a human
    trying to work out why an alert fired at 2am, and a format that needs Python
    to inspect is a format nobody inspects.
    """

    as_of: str
    conviction: dict[str, float] = field(default_factory=dict)
    fingerprint: str = ""
    inputs: str = ""
    """Hash of the data the ranking was computed from, so a run whose inputs
    are unchanged can decline to recompute a ranking that cannot have moved."""

    held: list[str] = field(default_factory=list)
    """The positions held at the last scan. A new position is new information
    even when the market data is not -- buying a name with conviction 0.1 is an
    immediate thesis break -- so a change here forces a full rescan."""

    alerted: list[str] = field(default_factory=list)
    """Names already announced and not yet re-armed -- the hysteresis latch.

    A symbol here has cleared `SCAN_FLOOR + ALERT_BAND` and has not since
    fallen below `SCAN_FLOOR - ALERT_BAND`, so it must not be announced again.
    Absent from the latch means armed."""

    def top_symbols(self, limit: int = 25) -> list[str]:
        """Saved JSON keys are alphabetical. Restore score order explicitly."""
        return sorted(self.conviction, key=lambda s: (-self.conviction[s], s))[:limit]

    @classmethod
    def load(cls, path: Path) -> ScanState:
        """A missing or unreadable state file yields an EMPTY state, never a crash.

        The consequence is deliberate and worth stating: the first run after a
        state loss reports every qualifying name as new. That is noisy exactly
        once, and it is far better than the alternative, which is a scan that
        dies in a scheduled task at 3am and is noticed a week later.
        """
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                as_of=str(raw.get("as_of", "")),
                conviction={
                    str(k): float(v) for k, v in raw.get("conviction", {}).items()
                },
                fingerprint=str(raw.get("fingerprint", "")),
                inputs=str(raw.get("inputs", "")),
                held=[str(h) for h in raw.get("held", [])],
                # A state written before the latch existed stored ONLY
                # above-floor names, and the operator has already been told
                # about every one of them. Treating them as armed would
                # announce the whole standing shortlist once on upgrade, so an
                # absent key latches them all. An explicit empty list is
                # honoured as an empty latch.
                alerted=(
                    sorted(str(k) for k in raw.get("conviction", {}))
                    if raw.get("alerted") is None
                    else [str(a) for a in raw["alerted"]]
                ),
            )
        except (OSError, ValueError, TypeError):
            return cls(as_of="", conviction={})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8"
        )


@dataclass
class ScanResult:
    """A ranked scan and, more importantly, what is different since last time."""

    as_of: str
    ranked: list[Candidate]
    new_candidates: list[Candidate] = field(default_factory=list)
    broken: list[tuple[str, str]] = field(default_factory=list)
    newly_covered: list[str] = field(default_factory=list)
    universe_size: int = 0
    scored_count: int = 0
    cold_start: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def worth_sending(self) -> bool:
        """Whether this run has anything a person needs to be interrupted for.

        A cold start is explicitly NOT worth sending. With no previous state
        every qualifying name is unseen, so an alert would be the whole ranked
        list dressed as news -- which is how a person learns to ignore the
        channel in week one. Unseen names still appear in the digest under
        their own heading; they just do not buzz a phone.
        """
        if self.cold_start:
            return bool(self.broken)
        return bool(self.new_candidates or self.broken or self.newly_covered)

    inputs: str = ""
    held: list[str] = field(default_factory=list)

    scored_conviction: dict[str, float] = field(default_factory=dict)
    """EVERY scored name's conviction, not only the surfaced ones.

    Persisting `ranked` alone was a silent defect: every member of `ranked` is
    at or above the floor by construction, while `new_candidates` asks for a
    previous reading BELOW it, so the intersection was empty and the digest's
    "NEW above the floor" section could never render. A name has to be
    remembered while it is out of favour for its return to be recognisable."""

    alerted: list[str] = field(default_factory=list)
    """The hysteresis latch to carry into the next run. See `ALERT_BAND`."""

    positions: list[tuple[str, float | None, float | None]] = field(
        default_factory=list
    )
    """Each held name as (symbol, conviction now, conviction at the last run).

    Reported, never alerted on: this must not affect `worth_sending` or the
    digest becomes a push every thirty minutes forever.

    The operator asked to be told when to EXIT, not only when to enter, and
    until now the only exit signal was a binary trip at `conviction_exit`. A
    name drifting from 0.70 to 0.35 never touches that wire, and "before it
    gets too significant" was the actual request. Showing the previous reading
    beside the current one surfaces the drift without inventing a threshold for
    how much drift is too much -- a number there would be unmeasured, and the
    operator reading two figures can see a trend the scan cannot responsibly
    call."""

    def save_state(self, path: Path) -> None:
        """Persist this run's readings so the next one has a baseline.

        Written AFTER the notification decision, never before: a crash between
        scanning and alerting must leave the previous baseline intact, so the
        transition is re-detected on the next run rather than silently consumed.
        """
        ScanState(
            as_of=self.as_of,
            # Falls back to the surfaced names when a caller supplies no full
            # map, which keeps older callers working -- but that fallback is
            # exactly the defect described on `scored_conviction`, so the
            # scheduled path always passes the whole thing.
            conviction=dict(self.scored_conviction)
            or {c.symbol: c.conviction for c in self.ranked},
            fingerprint=scoring_fingerprint(),
            inputs=self.inputs,
            held=sorted(self.held),
            alerted=sorted(self.alerted),
        ).save(path)

    def position_lines(self, *, floor: float | None = None) -> list[str]:
        """The operator's own positions and how they have drifted.

        Deliberately not an alert. It changes no `worth_sending` and fires no
        push; it is what the digest says when the operator opens it anyway.

        The entry floor is named beside each holding on purpose. Today's book
        scores S 0.40, RKLB 0.37 and VST 0.44 -- all comfortably above the 0.30
        exit floor and all far below the 0.72 entry floor, which means the scan
        would not OPEN any of them today while having no basis to close them
        either. That gap is real and is the operator's to judge; hiding it
        behind a binary break at 0.30 told them nothing until it was severe.
        """
        if not self.positions:
            return []
        # Resolved here, not in the signature: SCAN_FLOOR is defined below this
        # class and a default argument is evaluated at class-definition time.
        floor = SCAN_FLOOR if floor is None else floor
        lines = [f"positions ({len(self.positions)}):"]
        for symbol, now, before in self.positions:
            if now is None:
                lines.append(
                    f"  {symbol:<6} unscored -- no filings to score, so there "
                    "is no thesis here that can break"
                )
                continue
            if before is None:
                drift = "  no previous reading"
            else:
                delta = now - before
                drift = (
                    f"  was {before:.2f} ({delta:+.2f})"
                    if abs(delta) >= 0.005
                    else f"  was {before:.2f} (unchanged)"
                )
            mark = "" if now >= floor else "  below the entry floor"
            lines.append(f"  {symbol:<6} conviction {now:.2f}{drift}{mark}")
        lines.append(
            f"  a held name under {floor:.2f} is one this scan would not open "
            "today; that is not the same as a reason to sell, and nothing here "
            "is an instruction"
        )
        return lines

    def sector_mix(self, *, top: int = 3) -> list[str]:
        """How concentrated the shortlist is, against the universe it came from.

        A quality floor selects on a characteristic, and characteristics cluster
        in sectors, so a shortlist is routinely far less diversified than its
        length suggests. Measured on 2026-09-19: Energy was 8 of 25 names, 32%
        of the shortlist against 5.0% of the scored universe, a 6.4x
        enrichment. Read on a phone as twenty-five separate ideas, that is
        really one bet on the gas strip wearing eight tickers.

        This REPORTS and does not act. It changes no score, no ranking and no
        alert; `sizing.py` owns the concentration limits that actually bind.
        The operator asked for aggression and is entitled to it, but aggression
        chosen knowingly is a different thing from aggression arrived at by not
        looking, and only the digest is read at speed.

        Returns [] rather than guessing whenever the claim would be unsupported:
        no sector reference file, nothing ranked, or a universe too close in
        size to the shortlist for a base rate to mean anything.
        """
        try:
            from jarvis.apex.sizing import load_sectors

            sectors = load_sectors()
        except Exception:  # a missing reference file must not break the digest
            return []
        if not sectors or not self.ranked:
            return []

        def sector_of(symbol: str) -> str | None:
            entry = sectors.get(symbol)
            return entry[0] if entry and entry[0] else None

        shortlist = Counter(
            s for s in (sector_of(c.symbol) for c in self.ranked) if s
        )
        universe = Counter(
            s for s in (sector_of(k) for k in self.scored_conviction) if s
        )
        total = sum(universe.values())
        # Without a genuinely wider universe the base rate is the shortlist's
        # own composition and every enrichment is 1.0x, which reads as
        # reassurance it has not earned.
        if not shortlist or total < 5 * max(len(self.ranked), 1):
            return []

        ranked_n = sum(shortlist.values())
        lines = []
        parts = []
        for name, count in shortlist.most_common(top):
            share = count / ranked_n
            base = universe[name] / total
            parts.append(
                f"{name} {count} ({share:.0%}"
                + (f", {share / base:.1f}x base)" if base else ")")
            )
        lines.append("sector mix: " + "; ".join(parts))

        leader, count = shortlist.most_common(1)[0]
        if count / ranked_n >= 1 / 3:
            # A third is a convention and is labelled as one. It is not
            # calibrated against anything and is not a risk limit.
            lines.append(
                f"  NOTE {leader} is {count / ranked_n:.0%} of the shortlist. "
                "These names will tend to rise and fall together, so the list "
                "is shorter than it looks."
            )
        return lines

    def coverage_line(self) -> str:
        pct = self.scored_count / self.universe_size if self.universe_size else 0.0
        return (
            f"scored {self.scored_count} of {self.universe_size} "
            f"({pct:.0%}); the rest fell below the coverage floor"
        )

    def digest(self, *, top: int = 10) -> str:
        """The human-readable body. Short enough to read on a phone."""
        lines = [f"APEX scan {self.as_of}", self.coverage_line(), ""]

        if self.new_candidates:
            lines.append(f"NEW above the floor ({len(self.new_candidates)}):")
            lines.extend(
                f"  {c.symbol:<6} conviction {c.conviction:.2f}"
                + (f"  [missing {', '.join(c.missing)}]" if c.missing else "")
                for c in self.new_candidates
            )
            lines.append("")

        if self.broken:
            lines.append(f"THESIS BROKEN ({len(self.broken)}):")
            lines.extend(f"  {symbol:<6} {reason}" for symbol, reason in self.broken)
            lines.append("")

        if self.newly_covered:
            lines.append(
                f"UNSEEN, first reading ({len(self.newly_covered)}) -- could be "
                "new evidence or a new opportunity, this cannot tell which:"
            )
            lines.append("  " + ", ".join(self.newly_covered[:12]))
            if len(self.newly_covered) > 12:
                lines.append(f"  ... and {len(self.newly_covered) - 12} more")
            lines.append("")

        lines.append(f"top {min(top, len(self.ranked))} by conviction:")
        lines.extend(
            f"  {c.symbol:<6} {c.conviction:.2f}  coverage {c.coverage:.0%}"
            for c in self.ranked[:top]
        )
        lines.extend(["", *self.position_lines()])
        lines.extend(["", *self.sector_mix()])
        lines.extend(["", *(f"note  {n}" for n in self.notes)])
        lines.append("")
        lines.append(
            "Conviction is a ranking of evidence, NOT a calibrated expected "
            "return. Nothing here is sized or ordered."
        )
        return "\n".join(lines)


#: Conviction below which a name is not surfaced by the scan at all.
#:
#: A QUALITY bar, and deliberately not a percentile. A percentile always
#: surfaces its top n%, so in a market where nothing looks good it would
#: manufacture a shortlist out of the least-bad names and present it exactly as
#: it presents a real one. This floor can return nothing, and returning nothing
#: is a legitimate answer.
#:
#: Calibrated against the measured distribution rather than chosen for how it
#: reads. On the 1,964 names scored from the wide snapshot (2026-09-18), AFTER
#: the coverage shrinkage in `conviction.py`: mean 0.475, sd 0.128, max 0.799.
#:
#:     0.70 ->  34 names (1.7%)
#:     0.72 ->  23 names (1.2%)   <- ~p99, and fits under MAX_SURFACED
#:     0.75 ->   9 names (0.5%)
#:     0.78 ->   1 name  (0.1%)
#:
#: This number has now been set three times, which is the honest history: 0.55
#: on the 162-name panel, 0.75 on the unshrunk snapshot, 0.72 once shrinkage
#: compressed the top tail. Each move followed a measurement rather than a
#: preference, and each is recorded because a threshold whose provenance is
#: forgotten is a threshold nobody dares change.
#:
#: **A fixed floor is fragile across populations, which was demonstrated rather
#: than assumed.** Calibrated at 0.65 on the 162-name research panel it was p90
#: and surfaced 16 names. The same 0.65 against the 1,974-name snapshot surfaced
#: 150, because the wider population is tighter (sd 0.179 -> 0.141) and sits
#: higher. That is why `MAX_SURFACED` exists: the floor alone cannot be trusted
#: to stay sane when breadth changes, and breadth is the thing this project is
#: actively trying to increase.
SCAN_FLOOR = 0.72

#: Hard cap on how many names one scan will surface, applied after the floor.
#:
#: The floor answers "is this good enough to mention". This answers "how much can
#: a person read on a phone between classes". They are different questions and
#: conflating them is how an alert becomes a list nobody opens. When the cap
#: binds, the digest says so rather than silently truncating -- a shortlist that
#: is quietly the top 25 of 150 is a different claim from a shortlist of 25.
MAX_SURFACED = 25

#: Hysteresis around `SCAN_FLOOR`, applied to ALERTING only, never to ranking.
#:
#: A name is announced when it clears `SCAN_FLOOR + ALERT_BAND` and cannot be
#: announced again until it has fallen below `SCAN_FLOOR - ALERT_BAND`. What is
#: SURFACED is unaffected: the floor still decides the shortlist, and a latched
#: name stays in the digest's ranking the whole time. Only the push is damped.
#:
#: Chosen by measurement. Ninety trading days of real prices were replayed with
#: fundamentals held fixed -- not a backtest, no return computed, because the
#: crossing mechanism is driven by price, which moves daily, while fundamentals
#: move quarterly. The three market-cap-denominated ratios were rescaled by
#: p_snapshot/p_t, since earnings/mktcap moves inversely with price. Omitting
#: that rescale was the flaw in the first attempt at this measurement, which
#: moved `price` alone and so saw only the `trend` dimension flip.
#:
#: 26 names crossed the floor, 24 of them more than once, 156 crossings total
#: -- about 0.9 spurious announcements per trading day. The names that crossed
#: MOST had moved LEAST, because a crossing counts oscillation, not travel:
#: BCRX crossed 18 times without its conviction leaving 0.693-0.750.
#:
#:     band    alerts/90d   narrow flappers   DEC (travel 0.174)   HG (0.140)
#:     0.00       111        4-6 each              4                  4
#:     0.02        41        all 0                 4                  4
#:     0.03        32        all 0                 4                  0   <- signal lost
#:
#: 0.02 is the WIDEST band that silenced every narrow-range flapper while
#: preserving both genuine travellers. At 0.03 HG goes quiet, and a name that
#: moves 0.14 of conviction is news. A wider band is not safer here; it is
#: deafer.
ALERT_BAND = 0.02


def rank(
    scores: list[ConvictionScore],
    *,
    floor: float = SCAN_FLOOR,
    max_surfaced: int | None = MAX_SURFACED,
) -> tuple[list[Candidate], list[str]]:
    """Sort the scored names and report which were refused for thin evidence.

    `floor` is the conviction below which a name is not surfaced at all. It is
    deliberately well above `SizingPolicy.min_conviction` (0.35): the sizing
    layer's floor is "would I hold this at all", and a scan interrupting someone
    in a lecture should clear a much higher bar than that.
    """
    candidates = [c for c in (Candidate.from_score(s) for s in scores) if c is not None]
    qualifying = [c for c in candidates if c.conviction >= floor]
    qualifying.sort(key=lambda c: c.conviction, reverse=True)
    if max_surfaced is not None:
        qualifying = qualifying[:max_surfaced]
    unscored = [s.symbol for s in scores if not s.scored]
    return qualifying, unscored


def diff_against(
    previous: ScanState,
    ranked: list[Candidate],
    *,
    held: dict[str, float | None] | None = None,
    policy: ExitPolicy | None = None,
    floor: float = SCAN_FLOOR,
    scored: dict[str, float] | None = None,
    band: float = ALERT_BAND,
) -> ScanResult:
    """Compare this scan against the last one and decide what is worth sending.

    `held` maps a currently-held symbol to its conviction, or to None where the
    name could not be scored this run. A None is never a break -- see
    `exits.thesis_break` -- because a provider outage must not be able to
    generate sell alerts across a whole book at once.
    """
    policy = policy or ExitPolicy()
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")

    # A baseline scored by a different scorecard is not a baseline. Treating it
    # as one turns an edit to the weights into a shortlist of fake transitions.
    current = scoring_fingerprint()
    stale_scoring = bool(previous.conviction) and previous.fingerprint != current
    if stale_scoring:
        previous = ScanState(as_of=previous.as_of, conviction={}, fingerprint=current)

    # Every scored name, so a name can be remembered while it is out of favour.
    # Without the fallback an older caller would persist nothing at all.
    scored = dict(scored) if scored is not None else {c.symbol: c.conviction for c in ranked}

    # A name we have seen before and which has now cleared the floor by the
    # hysteresis band is a genuine transition: the same measurement, taken
    # twice, moved -- and moved far enough that a single dimension flipping
    # cannot account for it. `previous.alerted` is the latch: a name already
    # announced stays silent until it has fallen back through the lower edge.
    #
    # Both the previous-reading test and the latch are load-bearing and neither
    # is redundant. Oscillation ENTIRELY ABOVE the floor (0.56 <-> 0.58) is
    # caught by the previous reading never being below it. Oscillation ACROSS
    # the floor (0.54 <-> 0.58) defeats that test every time and is caught only
    # by the latch, which is the case the replay actually found.
    latch = set(previous.alerted)
    new_candidates = [
        c
        for c in ranked
        if c.symbol in previous.conviction
        and previous.conviction[c.symbol] < floor
        and c.symbol not in latch
        and c.conviction >= floor + band
    ]

    # Recompute the latch from THIS run's readings, for every scored name and
    # not merely the announced ones. Doing it here rather than in the alerting
    # branch is what keeps a cold start quiet on the run that follows it: the
    # standing shortlist latches even though nothing was announced.
    alerted = set(latch)
    for symbol, conviction in scored.items():
        if conviction >= floor + band:
            alerted.add(symbol)
        elif conviction < floor - band:
            alerted.discard(symbol)

    # A name scoreable for the first time is new EVIDENCE, not a new
    # opportunity, and the two must not be reported as the same event. It is
    # deliberately NOT in `new_candidates`: there is no previous reading to have
    # moved, so its appearance is equally consistent with its fundamentals
    # having just landed and with the market having repriced it, and this cannot
    # tell which.
    newly_covered = [c.symbol for c in ranked if c.symbol not in previous.conviction]

    broken: list[tuple[str, str]] = []
    positions: list[tuple[str, float | None, float | None]] = []
    for symbol, conviction in sorted((held or {}).items()):
        is_broken, reason = thesis_break(conviction, policy=policy)
        if is_broken:
            broken.append((symbol, reason))
        # `previous.conviction` only became able to answer this when the state
        # started carrying every scored name rather than the surfaced ones; a
        # held name is almost never in the top 25, so before that it was absent
        # from the baseline and no drift could be computed at all.
        positions.append((symbol, conviction, previous.conviction.get(symbol)))

    notes: list[str] = []
    if stale_scoring:
        notes.append(
            "the scorecard changed since the last run, so every name moved at "
            "once: the baseline was reset rather than reporting the whole "
            "shortlist as new. The next run has something comparable to diff against"
        )
    cold_start = not previous.conviction
    if cold_start and newly_covered:
        notes.append(
            f"cold start: no previous state, so all {len(newly_covered)} "
            "qualifying names are unseen rather than new. Not alerting on them "
            "-- the next run has something to compare against"
        )

    return ScanResult(
        as_of=now,
        ranked=ranked,
        new_candidates=new_candidates,
        broken=broken,
        newly_covered=newly_covered,
        cold_start=cold_start,
        notes=notes,
        scored_conviction=scored,
        alerted=sorted(alerted),
        positions=positions,
    )


def score_row(symbol: str, row: dict[str, float | None]) -> ConvictionScore:
    """Adapt one panel row to the scorecard.

    A thin translation layer on purpose. The panel's column names come from SEC
    filing chains and the scorecard's arguments are named for what they mean;
    mapping them here rather than renaming either keeps the panel faithful to
    the filings and the scorecard readable on its own.
    """
    # The filer's own tagged unit first, Tiingo's declaration second.
    #
    # The snapshot carries `reporting_currency` computed from the units the
    # company tagged on its core statements. That is the authoritative answer
    # and it covers every name in the local cache -- including the OTC foreign
    # ordinaries Tiingo does not list, where the previous fallback was a guess
    # from the shape of the ticker. The guess was wrong for Millicom and
    # ArcelorMittal, both of which tag USD.
    #
    # Tiingo remains the fallback because it answers for names whose filings
    # carry no usable monetary units at all, and because two independent
    # sources agreeing is worth more than either alone: on every case checked
    # they agree, BZ/CNY and ASX/TWD included.
    filed = row.get("reporting_currency")
    if isinstance(filed, str) and filed.upper() != "UNKNOWN":
        currency = filed.lower()
    else:
        currency = load_registry().reporting_currency(symbol)

    registry = load_registry()
    # Whether THIS row's ratios were already converted to USD. Read from the
    # panel rather than inferred: a row built before the conversion existed has
    # no such column, and defaulting to False keeps it on the old, safe path
    # where a foreign filer's market-cap ratios are discarded.
    return score(
        symbol,
        reporting_currency=currency,
        fx_converted=bool(row.get("fx_converted", False)),
        is_adr=registry.is_adr(symbol),
        share_class_ratio=known_mismatch(symbol),
        earnings_yield=row.get("earnings_yield"),
        ocf_yield=row.get("operating_cash_flow_yield"),
        book_to_market=row.get("book_to_market"),
        roe=row.get("return_on_equity"),
        operating_margin=row.get("operating_margin"),
        debt_to_equity=row.get("debt_to_equity"),
        accruals=row.get("accruals"),
        revenue_growth=row.get("revenue_growth"),
        earnings_growth=row.get("earnings_growth"),
        price=row.get("price"),
        sma_200=row.get("sma_200"),
        iv_rank_value=row.get("iv_rank"),
        skew=row.get("skew"),
        term_slope=row.get("term_slope"),
        volatility=row.get("volatility"),
        beta=row.get("beta"),
    )
