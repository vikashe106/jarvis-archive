"""Hypothesis specs: the experiment, fixed in writing before any data is read.

A spec is a YAML file. Everything that decides the outcome is in it -- the
signal, the universe and its floors, the entry and exit, the horizon, the cost
model, the tests and the pass thresholds -- so that "what I meant" cannot drift
after the result is known.

**The schema is closed.** An unknown key is an error, not something ignored. A
key the runner silently skipped would be a pass criterion the author believed
was in force and was not; and closing the schema is also what keeps a drafted
spec from carrying fields like `adopt` or `capital` that mean nothing here and
would read as though they did.

**Two hashes, for two different questions.**

- `spec_hash` covers the whole parsed document. It is the lock: the runner
  refuses a spec whose hash differs from the one recorded when it was
  registered. Comments and whitespace are free; any change to a value is not.
- `behaviour_hash` leaves out the prose (`id`, `title`, `rationale`,
  `prediction`, `drafted_by`, `registered`). It feeds the hypothesis-registry
  fingerprint, so the same experiment filed under a new name is refused as a
  duplicate instead of being counted as a fresh trial.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "CostModel",
    "EventFileSignal",
    "PriceRuleSignal",
    "RowFilter",
    "SignalSpec",
    "SpecError",
    "TestPlan",
    "Thresholds",
    "TradeRule",
    "Universe",
    "load_spec",
    "parse_spec",
]


class SpecError(ValueError):
    """A spec that cannot be run as written."""


_ID = re.compile(r"^SL-[A-Za-z0-9][A-Za-z0-9_-]{2,80}$")
_SYMBOL = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
_OPS = ("==", "!=", ">=", "<=", ">", "<", "in", "not_in")
_PROSE_FIELDS = ("id", "title", "rationale", "prediction", "drafted_by", "registered")

# The longest hold the lab will evaluate. The project is a 2-20 session swing
# system; a spec asking for more is testing a different business.
MAX_HORIZON_SESSIONS = 60


def _require_keys(where: str, data: Any, required: set[str], optional: set[str]) -> dict:
    if not isinstance(data, dict):
        raise SpecError(f"{where} must be a mapping, got {type(data).__name__}")
    keys = set(data)
    unknown = keys - required - optional
    if unknown:
        raise SpecError(
            f"{where}: unknown key(s) {sorted(unknown)}. The schema is closed; "
            "a key the runner ignored would be a criterion nobody enforced."
        )
    missing = required - keys
    if missing:
        raise SpecError(f"{where}: missing key(s) {sorted(missing)}")
    return data


def _date(where: str, value: Any) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError as exc:
        raise SpecError(f"{where}: {value!r} is not an ISO date") from exc


def _number(where: str, value: Any, *, low: float | None = None,
            high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SpecError(f"{where}: expected a number, got {value!r}")
    out = float(value)
    if low is not None and out < low:
        raise SpecError(f"{where}: {out} is below the minimum {low}")
    if high is not None and out > high:
        raise SpecError(f"{where}: {out} is above the maximum {high}")
    return out


def _integer(where: str, value: Any, *, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError(f"{where}: expected an integer, got {value!r}")
    if not low <= value <= high:
        raise SpecError(f"{where}: {value} is outside [{low}, {high}]")
    return int(value)


# -- components ---------------------------------------------------------------


@dataclass(frozen=True)
class Universe:
    """Which names are eligible on a signal date. Floors are on RAW prices.

    A price floor applied to split-adjusted history admits names that never
    traded anywhere near the floor (AITX passed a $3 filter at a nominal
    $470,000). The floors are about what could really have been bought, so they
    read the raw close and raw volume as of the signal date.
    """

    source: str  # "bar_store" | "symbols"
    min_price: float
    min_median_dollar_volume: float
    liquidity_lookback: int
    symbols: tuple[str, ...] = ()

    @classmethod
    def parse(cls, data: Any) -> Universe:
        d = _require_keys(
            "universe", data,
            {"source", "min_price", "min_median_dollar_volume", "liquidity_lookback"},
            {"symbols"},
        )
        source = str(d["source"])
        if source not in ("bar_store", "symbols"):
            raise SpecError("universe.source must be 'bar_store' or 'symbols'")
        symbols = tuple(str(s).strip().upper() for s in d.get("symbols") or ())
        if source == "symbols" and not symbols:
            raise SpecError("universe.source is 'symbols' but no symbols are listed")
        if source == "bar_store" and symbols:
            raise SpecError("universe.symbols is only meaningful with source 'symbols'")
        for s in symbols:
            if not _SYMBOL.match(s):
                raise SpecError(f"universe.symbols: {s!r} is not a ticker")
        return cls(
            source=source,
            min_price=_number("universe.min_price", d["min_price"], low=0.01),
            min_median_dollar_volume=_number(
                "universe.min_median_dollar_volume", d["min_median_dollar_volume"],
                low=1.0,
            ),
            liquidity_lookback=_integer(
                "universe.liquidity_lookback", d["liquidity_lookback"], low=5, high=250
            ),
            symbols=symbols,
        )


@dataclass(frozen=True)
class RowFilter:
    column: str
    op: str
    value: Any

    @classmethod
    def parse(cls, where: str, data: Any) -> RowFilter:
        d = _require_keys(where, data, {"column", "op", "value"}, set())
        op = str(d["op"])
        if op not in _OPS:
            raise SpecError(f"{where}.op must be one of {_OPS}, got {op!r}")
        value = d["value"]
        if op in ("in", "not_in") and not isinstance(value, list):
            raise SpecError(f"{where}: op {op!r} needs a list value")
        return cls(column=str(d["column"]), op=op, value=value)


@dataclass(frozen=True)
class EventFileSignal:
    """Events read from a local table, dated when they became PUBLIC.

    `known_date_column` must be the date the information reached the market (a
    filing date, an announcement date), never the date the underlying thing
    happened. Entry is the first session strictly after it, at the open.
    """

    path: str  # relative to the data root
    symbol_column: str
    known_date_column: str
    row_filters: tuple[RowFilter, ...] = ()
    value_columns: tuple[str, ...] = ()
    min_event_value: float | None = None
    price_column: str | None = None
    max_price_deviation: float | None = None
    kind: str = "event_file"

    @classmethod
    def parse(cls, data: dict) -> EventFileSignal:
        d = _require_keys(
            "signal", data,
            {"kind", "path", "symbol_column", "known_date_column"},
            {"row_filters", "value_columns", "min_event_value", "price_column",
             "max_price_deviation"},
        )
        path = str(d["path"])
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise SpecError(
                "signal.path must be relative to the data root and stay inside it"
            )
        filters = tuple(
            RowFilter.parse(f"signal.row_filters[{i}]", f)
            for i, f in enumerate(d.get("row_filters") or [])
        )
        value_columns = tuple(str(c) for c in d.get("value_columns") or ())
        min_value = d.get("min_event_value")
        if min_value is not None:
            if not value_columns:
                raise SpecError("signal.min_event_value needs signal.value_columns")
            min_value = _number("signal.min_event_value", min_value, low=0.0)
        price_column = d.get("price_column")
        deviation = d.get("max_price_deviation")
        if (price_column is None) != (deviation is None):
            raise SpecError(
                "signal.price_column and signal.max_price_deviation go together"
            )
        if deviation is not None:
            deviation = _number("signal.max_price_deviation", deviation,
                                low=0.01, high=1.0)
        return cls(
            path=path,
            symbol_column=str(d["symbol_column"]),
            known_date_column=str(d["known_date_column"]),
            row_filters=filters,
            value_columns=value_columns,
            min_event_value=min_value,
            price_column=None if price_column is None else str(price_column),
            max_price_deviation=deviation,
        )


@dataclass(frozen=True)
class PriceRuleSignal:
    """A threshold on one price-derived feature, known at the signal-date close."""

    feature: str  # "return" | "distance_from_sma" | "relative_dollar_volume"
    lookback: int
    op: str
    threshold: float
    kind: str = "price_rule"

    FEATURES = ("return", "distance_from_sma", "relative_dollar_volume")

    @classmethod
    def parse(cls, data: dict) -> PriceRuleSignal:
        d = _require_keys(
            "signal", data, {"kind", "feature", "lookback", "op", "threshold"}, set()
        )
        feature = str(d["feature"])
        if feature not in cls.FEATURES:
            raise SpecError(f"signal.feature must be one of {cls.FEATURES}")
        op = str(d["op"])
        if op not in (">=", "<=", ">", "<"):
            raise SpecError("signal.op for a price rule must be >=, <=, > or <")
        return cls(
            feature=feature,
            lookback=_integer("signal.lookback", d["lookback"], low=2, high=252),
            op=op,
            threshold=_number("signal.threshold", d["threshold"]),
        )


@dataclass(frozen=True)
class TradeRule:
    side: str
    entry: str
    horizon_sessions: int
    one_event_per_symbol_within: int

    @classmethod
    def parse(cls, data: Any) -> TradeRule:
        d = _require_keys(
            "trade", data,
            {"side", "entry", "horizon_sessions", "one_event_per_symbol_within"},
            set(),
        )
        side = str(d["side"])
        if side != "long":
            # Not a preference: the agentic account cannot short. A spec whose
            # return needs the short leg measures a portfolio nobody can own.
            raise SpecError("trade.side must be 'long'; the account cannot short")
        entry = str(d["entry"])
        if entry != "next_open":
            raise SpecError(
                "trade.entry must be 'next_open': the first session strictly "
                "after the signal is known, at its open"
            )
        horizon = _integer("trade.horizon_sessions", d["horizon_sessions"],
                           low=1, high=MAX_HORIZON_SESSIONS)
        dedupe = _integer("trade.one_event_per_symbol_within",
                          d["one_event_per_symbol_within"], low=0, high=252)
        return cls(side=side, entry=entry, horizon_sessions=horizon,
                   one_event_per_symbol_within=dedupe)


@dataclass(frozen=True)
class CostModel:
    round_trip_bps: float
    stress_round_trip_bps: float

    @classmethod
    def parse(cls, data: Any) -> CostModel:
        d = _require_keys("costs", data, {"round_trip_bps", "stress_round_trip_bps"},
                          set())
        base = _number("costs.round_trip_bps", d["round_trip_bps"], low=0.0)
        stress = _number("costs.stress_round_trip_bps", d["stress_round_trip_bps"],
                         low=0.0)
        if base < 21.6:
            # The measured project baseline. A cheaper assumption has to be
            # earned by a measurement (H-012efbe387 is that measurement, still
            # open), not asserted in a spec.
            raise SpecError("costs.round_trip_bps may not be below the 21.6bps baseline")
        if stress < base:
            raise SpecError("costs.stress_round_trip_bps must be >= round_trip_bps")
        return cls(round_trip_bps=base, stress_round_trip_bps=stress)


@dataclass(frozen=True)
class TestPlan:
    bootstrap_resamples: int
    permutation_draws: int
    walk_forward_folds: int
    seed: int

    __test__ = False  # not a pytest class, despite the name

    @classmethod
    def parse(cls, data: Any) -> TestPlan:
        d = _require_keys(
            "tests", data,
            {"bootstrap_resamples", "permutation_draws", "walk_forward_folds", "seed"},
            set(),
        )
        return cls(
            bootstrap_resamples=_integer("tests.bootstrap_resamples",
                                         d["bootstrap_resamples"], low=500, high=50_000),
            permutation_draws=_integer("tests.permutation_draws", d["permutation_draws"],
                                       low=200, high=20_000),
            walk_forward_folds=_integer("tests.walk_forward_folds",
                                        d["walk_forward_folds"], low=2, high=20),
            seed=_integer("tests.seed", d["seed"], low=0, high=2**32 - 1),
        )


@dataclass(frozen=True)
class Thresholds:
    alpha: float
    min_net_edge_bps: float
    placebo_percentile: float
    min_events: int
    min_signal_dates: int
    min_positive_fold_share: float

    @classmethod
    def parse(cls, data: Any) -> Thresholds:
        d = _require_keys(
            "thresholds", data,
            {"alpha", "min_net_edge_bps", "placebo_percentile", "min_events",
             "min_signal_dates", "min_positive_fold_share"},
            set(),
        )
        return cls(
            alpha=_number("thresholds.alpha", d["alpha"], low=1e-6, high=0.10),
            min_net_edge_bps=_number("thresholds.min_net_edge_bps",
                                     d["min_net_edge_bps"], low=0.0),
            placebo_percentile=_number("thresholds.placebo_percentile",
                                       d["placebo_percentile"], low=0.90, high=0.999),
            min_events=_integer("thresholds.min_events", d["min_events"],
                                low=30, high=1_000_000),
            min_signal_dates=_integer("thresholds.min_signal_dates",
                                      d["min_signal_dates"], low=20, high=100_000),
            min_positive_fold_share=_number("thresholds.min_positive_fold_share",
                                            d["min_positive_fold_share"],
                                            low=0.5, high=1.0),
        )


# -- the spec -----------------------------------------------------------------


@dataclass(frozen=True)
class SignalSpec:
    id: str
    title: str
    drafted_by: str  # "human" | "llm"
    registered: dt.date
    rationale: str
    prediction: str
    period_start: dt.date
    period_end: dt.date
    universe: Universe
    signal: EventFileSignal | PriceRuleSignal
    trade: TradeRule
    benchmark: str
    costs: CostModel
    tests: TestPlan
    thresholds: Thresholds
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    # -- identity ----------------------------------------------------------

    @property
    def spec_hash(self) -> str:
        """Hash of the whole parsed document: the lock."""
        return _hash(self.raw)

    @property
    def behaviour_hash(self) -> str:
        """Hash of what decides the outcome, without the prose."""
        return _hash({k: v for k, v in self.raw.items() if k not in _PROSE_FIELDS})

    @property
    def feature_family(self) -> str:
        if isinstance(self.signal, EventFileSignal):
            return f"signal_lab:event_file:{self.signal.path}"
        return f"signal_lab:price_rule:{self.signal.feature}"

    def describe_universe(self) -> str:
        u = self.universe
        names = "every symbol in the bar store" if u.source == "bar_store" else (
            f"{len(u.symbols)} listed symbols"
        )
        return (
            f"{names}; raw close >= ${u.min_price:g} and median raw dollar volume "
            f">= ${u.min_median_dollar_volume:,.0f} over {u.liquidity_lookback} "
            "sessions, both as of the signal date"
        )

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.raw, default=str))


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, list | tuple):
        return [_canonical(v) for v in value]
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        # 100000 and 100000.0 are the same threshold; they must hash the same.
        return int(value)
    return value


def _hash(data: dict[str, Any]) -> str:
    blob = json.dumps(_canonical(data), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


_TOP_REQUIRED = {
    "id", "title", "drafted_by", "registered", "rationale", "prediction", "period",
    "universe", "signal", "trade", "benchmark", "costs", "tests", "thresholds",
}


def parse_spec(data: Any) -> SignalSpec:
    d = _require_keys("spec", data, _TOP_REQUIRED, set())

    spec_id = str(d["id"])
    if not _ID.match(spec_id):
        raise SpecError(
            f"id {spec_id!r} must look like SL-<name> (letters, digits, - and _)"
        )
    drafted_by = str(d["drafted_by"])
    if drafted_by not in ("human", "llm"):
        raise SpecError("drafted_by must be 'human' or 'llm'")
    for prose in ("title", "rationale", "prediction"):
        if not str(d[prose]).strip():
            raise SpecError(f"{prose} must not be empty")

    period = _require_keys("period", d["period"], {"start", "end"}, set())
    start = _date("period.start", period["start"])
    end = _date("period.end", period["end"])
    if end <= start:
        raise SpecError("period.end must be after period.start")

    signal_data = d["signal"]
    if not isinstance(signal_data, dict) or "kind" not in signal_data:
        raise SpecError("signal must be a mapping with a 'kind'")
    kind = signal_data["kind"]
    if kind == "event_file":
        signal: EventFileSignal | PriceRuleSignal = EventFileSignal.parse(signal_data)
    elif kind == "price_rule":
        signal = PriceRuleSignal.parse(signal_data)
    else:
        raise SpecError("signal.kind must be 'event_file' or 'price_rule'")

    benchmark = str(d["benchmark"]).strip().upper()
    if not _SYMBOL.match(benchmark):
        raise SpecError(f"benchmark {benchmark!r} is not a ticker")

    return SignalSpec(
        id=spec_id,
        title=str(d["title"]).strip(),
        drafted_by=drafted_by,
        registered=_date("registered", d["registered"]),
        rationale=str(d["rationale"]).strip(),
        prediction=str(d["prediction"]).strip(),
        period_start=start,
        period_end=end,
        universe=Universe.parse(d["universe"]),
        signal=signal,
        trade=TradeRule.parse(d["trade"]),
        benchmark=benchmark,
        costs=CostModel.parse(d["costs"]),
        tests=TestPlan.parse(d["tests"]),
        thresholds=Thresholds.parse(d["thresholds"]),
        raw=_canonical(d),
    )


def load_spec(path: Path | str) -> SignalSpec:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SpecError(f"{path.name}: not valid YAML ({exc})") from exc
    try:
        return parse_spec(data)
    except SpecError as exc:
        raise SpecError(f"{path.name}: {exc}") from exc


def spec_summary(spec: SignalSpec) -> dict[str, Any]:
    """The decision-relevant fields, flattened, for a ledger entry."""
    return {
        "spec_id": spec.id,
        "spec_hash": spec.spec_hash,
        "behaviour_hash": spec.behaviour_hash,
        "drafted_by": spec.drafted_by,
        "registered": spec.registered.isoformat(),
        "signal": asdict(spec.signal),
        "trade": asdict(spec.trade),
        "universe": asdict(spec.universe),
        "thresholds": asdict(spec.thresholds),
        "tests": asdict(spec.tests),
    }
