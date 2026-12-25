"""Two-group hypotheses: is the outcome after A different from the outcome after B?

The event specs in `spec.py` ask whether trades after a signal beat a
benchmark. Some ideas are comparisons instead, and testing each side alone
answers the wrong question:

- `market_timing`: the index's forward return on days a market condition holds
  versus every other day (spec 1: SPY at a 20-day high while IWM is not up).
- `arm_difference`: two kinds of the same stock entry (spec 2: breakouts when
  ADX says the name is trending versus when it says it is ranging). The
  hypothesis is about the DIFFERENCE, so the difference is what gets the
  interval, the p-value and the placebo.

**Frozen in the YAML:** the conditions, the horizons, the direction of the
prediction, the discovery and out-of-sample periods, the cost model, the test
sizes and every threshold. The gate reads only the discovery period. The
out-of-sample period is reported beside it and never feeds back into the gate,
so it cannot be used to rescue a discovery failure.

**Inference treats dates as the unit, and dependence as real.**

- Observations are one number per signal date (per arm), never per trade.
- The difference's variance is Newey-West on its influence function summed
  per session, lag at least the horizon -- the Driscoll-Kraay form, which is
  what overlapping windows on a shared calendar need.
- The bootstrap resamples calendar MONTHS with replacement, so a whole month
  of overlapping windows moves together.
- The placebo keeps the timing structure and destroys only the claimed link:
  the market-timing indicator is shifted circularly through the period (its
  clustering survives, its alignment with returns does not); the arm labels are
  shuffled among entries in the same month.

**Costs.** `adv_ladder` charges each trade by its trailing median raw dollar
volume, using the rungs `mac/cost_model.py` declared before any of these
results existed; `flat` is for an index switch.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from jarvis.research.signal_lab.data import Panel, PanelError, _frames, load_panel
from jarvis.research.signal_lab.evaluate import (
    SPLIT_BUG_CANARY,
    GateResult,
    LabResult,
    _multiple_testing,
    _window_returns,
)
from jarvis.research.signal_lab.spec import (
    _ID,
    _PROSE_FIELDS,
    _SYMBOL,
    MAX_HORIZON_SESSIONS,
    SignalSpec,
    SpecError,
    Universe,
    _canonical,
    _date,
    _hash,
    _integer,
    _number,
    _require_keys,
    parse_spec,
)
from jarvis.research.validation import normal_cdf
from jarvis.storage.bars import BarRepository

__all__ = [
    "ArmDifferenceDesign",
    "ComparisonSpec",
    "Condition",
    "MarketTimingDesign",
    "evaluate_comparison",
    "load_lab_spec",
    "parse_comparison",
    "wisdom_mark",
]

FEATURES = ("return", "closing_high", "distance_from_sma", "adx", "adx_change")
_COMPARE_OPS = (">=", "<=", ">", "<")
_DIRECTIONS = {"market_timing": ("lower", "higher"), "arm_difference": ("a_above_b",)}


# -- the schema ----------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    """`feature(lookback) op threshold`, read at the signal session's close.

    closing_high      close / max(close over `lookback` sessions) - 1; 0 at a high
    distance_from_sma close / mean(close over `lookback`) - 1
    return            close / close `lookback` sessions earlier - 1
    adx               Wilder's ADX with period `lookback`
    adx_change        ADX(lookback) minus its value `over` sessions earlier
    """

    feature: str
    lookback: int
    op: str
    threshold: float
    over: int | None = None
    symbol: str | None = None

    @classmethod
    def parse(cls, where: str, data: Any, *, with_symbol: bool) -> Condition:
        required = {"feature", "lookback", "op", "threshold"}
        optional = {"over"}
        if with_symbol:
            required = required | {"symbol"}
        d = _require_keys(where, data, required, optional)
        feature = str(d["feature"])
        if feature not in FEATURES:
            raise SpecError(f"{where}.feature must be one of {FEATURES}")
        op = str(d["op"])
        if op not in _COMPARE_OPS:
            raise SpecError(f"{where}.op must be one of {_COMPARE_OPS}")
        over = d.get("over")
        if feature == "adx_change":
            if over is None:
                raise SpecError(f"{where}: adx_change needs 'over'")
            over = _integer(f"{where}.over", over, low=1, high=60)
        elif over is not None:
            raise SpecError(f"{where}: 'over' only applies to adx_change")
        symbol = None
        if with_symbol:
            symbol = str(d["symbol"]).strip().upper()
            if not _SYMBOL.match(symbol):
                raise SpecError(f"{where}.symbol {symbol!r} is not a ticker")
        return cls(
            feature=feature,
            lookback=_integer(f"{where}.lookback", d["lookback"], low=2, high=252),
            op=op,
            threshold=_number(f"{where}.threshold", d["threshold"]),
            over=over,
            symbol=symbol,
        )

    def describe(self) -> str:
        name = f"{self.feature}({self.lookback}"
        name += f", over {self.over})" if self.over else ")"
        prefix = f"{self.symbol} " if self.symbol else ""
        return f"{prefix}{name} {self.op} {self.threshold:g}"


def _conditions(where: str, data: Any, *, with_symbol: bool) -> tuple[Condition, ...]:
    if not isinstance(data, list) or not data:
        raise SpecError(f"{where} must be a non-empty list of conditions")
    return tuple(Condition.parse(f"{where}[{i}]", c, with_symbol=with_symbol)
                 for i, c in enumerate(data))


@dataclass(frozen=True)
class MarketTimingDesign:
    traded: str
    conditions: tuple[Condition, ...]
    horizons: tuple[int, ...]  # the first is primary; the gate reads it alone
    direction: str  # "lower" | "higher": the signal days' forward return vs the rest
    kind: str = "market_timing"

    @property
    def symbols(self) -> list[str]:
        return sorted({self.traded, *(c.symbol for c in self.conditions if c.symbol)})


@dataclass(frozen=True)
class Arm:
    name: str
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class ArmDifferenceDesign:
    entry: tuple[Condition, ...]
    arm_a: Arm
    arm_b: Arm
    horizon_sessions: int
    one_event_per_symbol_within: int
    benchmarks: tuple[str, ...]  # the first is primary
    direction: str = "a_above_b"
    kind: str = "arm_difference"


@dataclass(frozen=True)
class Periods:
    discovery_start: dt.date
    discovery_end: dt.date
    oos_start: dt.date
    oos_end: dt.date


@dataclass(frozen=True)
class ComparisonCosts:
    """`flat`: one round trip for every trade. `adv_ladder`: by liquidity rung.

    Rungs are (min median raw dollar volume, base bps, stress bps), descending.
    """

    model: str
    round_trip_bps: float = 0.0
    stress_round_trip_bps: float = 0.0
    rungs: tuple[tuple[float, float, float], ...] = ()

    def per_trade(self, median_dollar_volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model == "flat":
            n = median_dollar_volume.size
            return (np.full(n, self.round_trip_bps / 1e4),
                    np.full(n, self.stress_round_trip_bps / 1e4))
        adv = np.nan_to_num(median_dollar_volume, nan=0.0)
        base = np.full(adv.size, self.rungs[-1][1])
        stress = np.full(adv.size, self.rungs[-1][2])
        # Walk from the least liquid rung up, so the highest rung met wins.
        for min_adv, b, s in reversed(self.rungs):
            hit = adv >= min_adv
            base[hit] = b
            stress[hit] = s
        return base / 1e4, stress / 1e4

    @property
    def label(self) -> str:
        if self.model == "flat":
            return f"flat {self.round_trip_bps:g}/{self.stress_round_trip_bps:g} bps"
        return "ADV ladder " + ", ".join(
            f">=${r[0] / 1e6:g}M {r[1]:g}/{r[2]:g}" for r in self.rungs
        ) + " bps"


@dataclass(frozen=True)
class ComparisonTests:
    bootstrap_resamples: int
    permutation_draws: int
    seed: int
    oos_alpha: float  # the out-of-sample bar for "confirmed", one-sided

    __test__ = False  # not a pytest class


@dataclass(frozen=True)
class ComparisonThresholds:
    alpha: float
    min_net_edge_bps: float
    placebo_percentile: float
    min_group_dates: int
    min_episodes: int


@dataclass
class ComparisonSpec:
    id: str
    title: str
    drafted_by: str
    registered: dt.date
    rationale: str
    prediction: str
    design: MarketTimingDesign | ArmDifferenceDesign
    periods: Periods
    universe: Universe | None
    costs: ComparisonCosts
    tests: ComparisonTests
    thresholds: ComparisonThresholds
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def spec_hash(self) -> str:
        return _hash(self.raw)

    @property
    def behaviour_hash(self) -> str:
        return _hash({k: v for k, v in self.raw.items() if k not in _PROSE_FIELDS})

    @property
    def period_start(self) -> dt.date:
        return self.periods.discovery_start

    @property
    def period_end(self) -> dt.date:
        return self.periods.oos_end

    @property
    def benchmark(self) -> str:
        if isinstance(self.design, MarketTimingDesign):
            return self.design.traded
        return self.design.benchmarks[0]

    @property
    def feature_family(self) -> str:
        features = sorted({c.feature for c in self._all_conditions()})
        return f"signal_lab:{self.design.kind}:{'+'.join(features)}"

    @property
    def horizon_label(self) -> str:
        if isinstance(self.design, MarketTimingDesign):
            return "/".join(str(h) for h in self.design.horizons) + " sessions"
        return f"{self.design.horizon_sessions} sessions"

    def _all_conditions(self) -> list[Condition]:
        d = self.design
        if isinstance(d, MarketTimingDesign):
            return list(d.conditions)
        return [*d.entry, *d.arm_a.conditions, *d.arm_b.conditions]

    def describe_universe(self) -> str:
        if isinstance(self.design, MarketTimingDesign):
            return f"{self.design.traded} only (index timing)"
        u = self.universe
        assert u is not None
        return (
            f"every symbol in the bar store; raw close >= ${u.min_price:g} and median "
            f"raw dollar volume >= ${u.min_median_dollar_volume:,.0f} over "
            f"{u.liquidity_lookback} sessions, as of the signal date"
        )

    def registration_criteria(self) -> dict[str, Any]:
        p = self.periods
        return {
            "design": self.design.kind,
            "period": f"discovery {p.discovery_start} to {p.discovery_end}; "
                      f"out-of-sample {p.oos_start} to {p.oos_end}",
            "benchmark": self.benchmark,
            "cost_model": self.costs.label,
            **{f"threshold_{k}": v for k, v in self.thresholds.__dict__.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw)


_TOP_REQUIRED = {
    "id", "title", "drafted_by", "registered", "rationale", "prediction", "design",
    "periods", "costs", "tests", "thresholds",
}


def _parse_design(data: Any) -> MarketTimingDesign | ArmDifferenceDesign:
    if not isinstance(data, dict) or "kind" not in data:
        raise SpecError("design must be a mapping with a 'kind'")
    kind = data["kind"]
    if kind == "market_timing":
        d = _require_keys("design", data,
                          {"kind", "traded", "conditions", "horizons", "direction"}, set())
        traded = str(d["traded"]).strip().upper()
        if not _SYMBOL.match(traded):
            raise SpecError(f"design.traded {traded!r} is not a ticker")
        horizons = d["horizons"]
        if not isinstance(horizons, list) or not horizons:
            raise SpecError("design.horizons must be a non-empty list")
        parsed = tuple(_integer("design.horizons", h, low=1, high=MAX_HORIZON_SESSIONS)
                       for h in horizons)
        if len(set(parsed)) != len(parsed):
            raise SpecError("design.horizons has a duplicate")
        direction = str(d["direction"])
        if direction not in _DIRECTIONS["market_timing"]:
            raise SpecError("design.direction must be 'lower' or 'higher'")
        return MarketTimingDesign(
            traded=traded,
            conditions=_conditions("design.conditions", d["conditions"], with_symbol=True),
            horizons=parsed,
            direction=direction,
        )
    if kind == "arm_difference":
        d = _require_keys(
            "design", data,
            {"kind", "entry", "arm_a", "arm_b", "horizon_sessions",
             "one_event_per_symbol_within", "benchmarks", "direction"}, set(),
        )
        arms = []
        for key in ("arm_a", "arm_b"):
            a = _require_keys(f"design.{key}", d[key], {"name", "conditions"}, set())
            arms.append(Arm(str(a["name"]).strip(), _conditions(
                f"design.{key}.conditions", a["conditions"], with_symbol=False)))
        benchmarks = d["benchmarks"]
        if not isinstance(benchmarks, list) or not benchmarks:
            raise SpecError("design.benchmarks must be a non-empty list")
        benches = tuple(str(b).strip().upper() for b in benchmarks)
        for b in benches:
            if not _SYMBOL.match(b):
                raise SpecError(f"design.benchmarks: {b!r} is not a ticker")
        if str(d["direction"]) != "a_above_b":
            raise SpecError("design.direction must be 'a_above_b' (name arm_a the arm "
                            "predicted to do better)")
        return ArmDifferenceDesign(
            entry=_conditions("design.entry", d["entry"], with_symbol=False),
            arm_a=arms[0],
            arm_b=arms[1],
            horizon_sessions=_integer("design.horizon_sessions", d["horizon_sessions"],
                                      low=1, high=MAX_HORIZON_SESSIONS),
            one_event_per_symbol_within=_integer(
                "design.one_event_per_symbol_within", d["one_event_per_symbol_within"],
                low=0, high=252),
            benchmarks=benches,
        )
    raise SpecError("design.kind must be 'market_timing' or 'arm_difference'")


def _parse_costs(data: Any) -> ComparisonCosts:
    if not isinstance(data, dict) or "model" not in data:
        raise SpecError("costs must be a mapping with a 'model'")
    if data["model"] == "flat":
        d = _require_keys("costs", data,
                          {"model", "round_trip_bps", "stress_round_trip_bps"}, {"source"})
        base = _number("costs.round_trip_bps", d["round_trip_bps"], low=1.0)
        stress = _number("costs.stress_round_trip_bps", d["stress_round_trip_bps"], low=base)
        return ComparisonCosts("flat", base, stress)
    if data["model"] == "adv_ladder":
        d = _require_keys("costs", data, {"model", "rungs"}, {"source"})
        rungs = []
        for i, r in enumerate(d["rungs"] or []):
            if not isinstance(r, list) or len(r) != 3:
                raise SpecError(f"costs.rungs[{i}] must be [min_adv, base_bps, stress_bps]")
            min_adv = _number(f"costs.rungs[{i}][0]", r[0], low=0.0)
            base = _number(f"costs.rungs[{i}][1]", r[1], low=1.0)
            stress = _number(f"costs.rungs[{i}][2]", r[2], low=base)
            rungs.append((min_adv, base, stress))
        if not rungs or rungs[-1][0] != 0.0:
            raise SpecError("costs.rungs must end with a rung at min_adv 0")
        if any(a[0] <= b[0] for a, b in pairwise(rungs)):
            raise SpecError("costs.rungs must be in descending order of min_adv")
        if any(a[1] > b[1] for a, b in pairwise(rungs)):
            raise SpecError("costs.rungs: a less liquid rung may not cost less")
        return ComparisonCosts("adv_ladder", rungs=tuple(rungs))
    raise SpecError("costs.model must be 'flat' or 'adv_ladder'")


def parse_comparison(data: Any) -> ComparisonSpec:
    if not isinstance(data, dict):
        raise SpecError("spec must be a mapping")
    design = _parse_design(data.get("design"))
    optional = {"universe"} if isinstance(design, ArmDifferenceDesign) else set()
    d = _require_keys("spec", data, _TOP_REQUIRED | optional, set())

    spec_id = str(d["id"])
    if not _ID.match(spec_id):
        raise SpecError(f"id {spec_id!r} must look like SL-<name>")
    drafted_by = str(d["drafted_by"])
    if drafted_by not in ("human", "llm"):
        raise SpecError("drafted_by must be 'human' or 'llm'")
    for prose in ("title", "rationale", "prediction"):
        if not str(d[prose]).strip():
            raise SpecError(f"{prose} must not be empty")

    p = _require_keys("periods", d["periods"], {"discovery", "out_of_sample"}, set())
    disc = _require_keys("periods.discovery", p["discovery"], {"start", "end"}, set())
    oos = _require_keys("periods.out_of_sample", p["out_of_sample"], {"start", "end"}, set())
    periods = Periods(_date("periods.discovery.start", disc["start"]),
                      _date("periods.discovery.end", disc["end"]),
                      _date("periods.out_of_sample.start", oos["start"]),
                      _date("periods.out_of_sample.end", oos["end"]))
    if not (periods.discovery_start < periods.discovery_end < periods.oos_start
            < periods.oos_end):
        raise SpecError("periods must run discovery then out-of-sample, without overlap")

    universe = None
    if isinstance(design, ArmDifferenceDesign):
        if "universe" not in d:
            raise SpecError("an arm_difference spec needs a universe")
        universe = Universe.parse(d["universe"])

    t = _require_keys("tests", d["tests"], {"bootstrap_resamples", "permutation_draws",
                                            "seed", "oos_alpha"}, set())
    tests = ComparisonTests(
        bootstrap_resamples=_integer("tests.bootstrap_resamples", t["bootstrap_resamples"],
                                     low=500, high=50_000),
        permutation_draws=_integer("tests.permutation_draws", t["permutation_draws"],
                                   low=200, high=20_000),
        seed=_integer("tests.seed", t["seed"], low=0, high=2**31 - 1),
        oos_alpha=_number("tests.oos_alpha", t["oos_alpha"], low=0.001, high=0.20),
    )
    # Episodes (runs of signal days) are the independent sample of an index
    # timing rule; an arm test's dates are its sample, so it has no such key.
    episode_key = {"min_episodes"} if isinstance(design, MarketTimingDesign) else set()
    h = _require_keys("thresholds", d["thresholds"],
                      {"alpha", "min_net_edge_bps", "placebo_percentile",
                       "min_group_dates"} | episode_key, set())
    thresholds = ComparisonThresholds(
        alpha=_number("thresholds.alpha", h["alpha"], low=1e-6, high=0.10),
        min_net_edge_bps=_number("thresholds.min_net_edge_bps", h["min_net_edge_bps"],
                                 low=0.0),
        placebo_percentile=_number("thresholds.placebo_percentile",
                                   h["placebo_percentile"], low=0.90, high=0.999),
        min_group_dates=_integer("thresholds.min_group_dates", h["min_group_dates"],
                                 low=20, high=100_000),
        min_episodes=(_integer("thresholds.min_episodes", h["min_episodes"], low=5,
                               high=10_000) if episode_key else 0),
    )
    return ComparisonSpec(
        id=spec_id,
        title=str(d["title"]).strip(),
        drafted_by=drafted_by,
        registered=_date("registered", d["registered"]),
        rationale=str(d["rationale"]).strip(),
        prediction=str(d["prediction"]).strip(),
        design=design,
        periods=periods,
        universe=universe,
        costs=_parse_costs(d["costs"]),
        tests=tests,
        thresholds=thresholds,
        raw=_canonical(d),
    )


def load_lab_spec(path: Path | str) -> SignalSpec | ComparisonSpec:
    """Either kind of spec; a top-level `design` key marks a comparison."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SpecError(f"{path.name}: not valid YAML ({exc})") from exc
    try:
        if isinstance(data, dict) and "design" in data:
            return parse_comparison(data)
        return parse_spec(data)
    except SpecError as exc:
        raise SpecError(f"{path.name}: {exc}") from exc


# -- features --------------------------------------------------------------------


def wilder_adx(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
               period: int) -> pd.DataFrame:
    """Wilder's ADX. Smoothing is his running average (alpha = 1 / period).

    Ratios of Wilder sums equal ratios of Wilder averages, so the averaged form
    gives the same DI and ADX as the textbook sums. Gaps stay gaps: a session a
    name did not print contributes nothing and is not filled.
    """
    prev_close = close.shift(1)
    tr = pd.DataFrame(
        np.fmax(np.fmax((high - low).to_numpy(), (high - prev_close).abs().to_numpy()),
                (low - prev_close).abs().to_numpy()),
        index=close.index, columns=close.columns,
    ).where(high.notna() & low.notna() & prev_close.notna())
    up = high - high.shift(1)
    down = low.shift(1) - low
    plus_dm = up.where((up > down) & (up > 0), 0.0).where(up.notna() & down.notna())
    minus_dm = down.where((down > up) & (down > 0), 0.0).where(up.notna() & down.notna())

    def rma(x: pd.DataFrame) -> pd.DataFrame:
        return x.ewm(alpha=1.0 / period, adjust=False, min_periods=period,
                     ignore_na=True).mean()

    atr = rma(tr)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * rma(plus_dm) / atr
        minus_di = 100.0 * rma(minus_dm) / atr
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    dx = dx.replace([np.inf, -np.inf], np.nan)
    return rma(dx)


def feature_frame(cond: Condition, close: pd.DataFrame, high: pd.DataFrame | None,
                  low: pd.DataFrame | None) -> pd.DataFrame:
    n = cond.lookback
    if cond.feature == "return":
        return close / close.shift(n) - 1.0
    if cond.feature == "closing_high":
        return close / close.rolling(n, min_periods=n).max() - 1.0
    if cond.feature == "distance_from_sma":
        return close / close.rolling(n, min_periods=n).mean() - 1.0
    if high is None or low is None:
        raise PanelError(f"{cond.feature} needs high and low prices")
    adx = wilder_adx(high, low, close, n)
    if cond.feature == "adx":
        return adx
    assert cond.over is not None
    return adx - adx.shift(cond.over)


def _holds(cond: Condition, values: pd.DataFrame) -> np.ndarray:
    x = values.to_numpy(dtype="float64")
    th = cond.threshold
    with np.errstate(invalid="ignore"):
        out = {">=": x >= th, "<=": x <= th, ">": x > th, "<": x < th}[cond.op]
    return out & np.isfinite(x)


def _all_hold(conds: tuple[Condition, ...], close: pd.DataFrame,
              high: pd.DataFrame | None, low: pd.DataFrame | None,
              cache: dict[tuple, pd.DataFrame]) -> np.ndarray:
    mask = np.ones(close.shape, dtype=bool)
    for c in conds:
        key = (c.feature, c.lookback, c.over)
        if key not in cache:
            cache[key] = feature_frame(c, close, high, low)
        mask &= _holds(c, cache[key])
    return mask


# -- statistics on a difference ---------------------------------------------------


def _nw_rule(n: int) -> int:
    return int(math.floor(4.0 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))


def nw_difference(session: np.ndarray, in_a: np.ndarray, y: np.ndarray,
                  horizon: int) -> dict[str, float]:
    """mean(y | A) - mean(y | B), with a Newey-West variance from its influence.

    Each observation's influence on the difference is (y - mean_A) / n_A in A
    and -(y - mean_B) / n_B in B. Summing influences per session and taking the
    Bartlett-weighted long-run variance of that sum handles both several
    observations on one session and overlap across neighbouring sessions.
    """
    a = in_a.astype(bool)
    n_a, n_b = int(a.sum()), int((~a).sum())
    if n_a < 2 or n_b < 2:
        return {"diff": math.nan, "se": math.nan, "t": math.nan, "lags": 0}
    m_a, m_b = float(y[a].mean()), float(y[~a].mean())
    psi_obs = np.where(a, (y - m_a) / n_a, -(y - m_b) / n_b)
    offset = session - session.min()
    psi = np.bincount(offset, weights=psi_obs)
    lags = max(_nw_rule(int(np.unique(session).size)), horizon)
    var = float(psi @ psi)
    for k in range(1, min(lags, psi.size - 1) + 1):
        var += 2.0 * (1.0 - k / (lags + 1.0)) * float(psi[k:] @ psi[:-k])
    se = math.sqrt(max(var, 1e-18))
    diff = m_a - m_b
    return {"diff": diff, "se": se, "t": diff / se, "lags": int(lags)}


def month_bootstrap(month: np.ndarray, in_a: np.ndarray, y: np.ndarray, sign: float,
                    resamples: int, seed: int) -> dict[str, Any]:
    """Resample calendar months with replacement; the statistic is sign * diff."""
    codes, inv = np.unique(month, return_inverse=True)
    a = in_a.astype(bool)
    s_a = np.bincount(inv, weights=np.where(a, y, 0.0), minlength=codes.size)
    n_a = np.bincount(inv, weights=a.astype(float), minlength=codes.size)
    s_b = np.bincount(inv, weights=np.where(a, 0.0, y), minlength=codes.size)
    n_b = np.bincount(inv, weights=(~a).astype(float), minlength=codes.size)
    point = sign * (s_a.sum() / n_a.sum() - s_b.sum() / n_b.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, codes.size, size=(resamples, codes.size))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = sign * (s_a[idx].sum(1) / n_a[idx].sum(1) - s_b[idx].sum(1) / n_b[idx].sum(1))
    draws = draws[np.isfinite(draws)]
    p = float((1 + np.sum(draws - point >= point)) / (1 + draws.size))
    return {
        "effect": float(point),
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "p_one_sided": p,
        "months": int(codes.size),
        "resamples": int(draws.size),
    }


def _p_from_t(t: float, sign: float) -> float:
    if not math.isfinite(t):
        return 1.0
    return 1.0 - normal_cdf(sign * t)


def _month_codes(dates: pd.DatetimeIndex | np.ndarray) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    return (d.year * 12 + d.month).to_numpy()


def _halves(dates: np.ndarray, in_a: np.ndarray, y: np.ndarray, sign: float) -> list[float]:
    order = np.argsort(dates, kind="stable")
    cut = dates[order][len(order) // 2]
    out = []
    for part in (dates < cut, dates >= cut):
        a, b = part & in_a, part & ~in_a
        if a.sum() < 2 or b.sum() < 2:
            out.append(math.nan)
        else:
            out.append(float(sign * (y[a].mean() - y[b].mean()) * 1e4))
    return out


def episodes(flags: np.ndarray, gap: int) -> int:
    """Runs of True separated by more than `gap` sessions: the independent bets."""
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return 0
    return int(1 + np.sum(np.diff(idx) > gap))


# -- market timing -------------------------------------------------------------------


@dataclass
class _Series:
    dates: pd.DatetimeIndex
    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    traded_open: np.ndarray
    traded_close: np.ndarray


def _index_series(repo: BarRepository, design: MarketTimingDesign, start: dt.date,
                  end: dt.date) -> _Series:
    frames = {}
    for symbol in design.symbols:
        got = _frames(repo, symbol, start, end)
        if got is None:
            raise PanelError(f"{symbol} has no bars between {start} and {end}")
        frames[symbol] = got[1]
    traded = frames[design.traded]
    dates = pd.DatetimeIndex(pd.to_datetime(traded["date"])).sort_values()

    def col(symbol: str, column: str) -> np.ndarray:
        f = frames[symbol]
        s = pd.Series(f[column].to_numpy(dtype="float64"), index=pd.to_datetime(f["date"]))
        return s[~s.index.duplicated(keep="last")].reindex(dates).to_numpy()

    def table(column: str) -> pd.DataFrame:
        return pd.DataFrame({s: col(s, column) for s in design.symbols}, index=dates)

    return _Series(dates=dates, close=table("close"), high=table("high"), low=table("low"),
                   traded_open=col(design.traded, "open"),
                   traded_close=col(design.traded, "close"))


def _market_obs(series: _Series, design: MarketTimingDesign, horizon: int,
                start: dt.date, end: dt.date, signal: np.ndarray) -> dict[str, np.ndarray]:
    t_all = np.arange(series.dates.size)
    entry, exit_ = t_all + 1, t_all + horizon
    ok = exit_ <= series.dates.size - 1
    t = t_all[ok]
    entry, exit_ = entry[ok], exit_[ok]
    entry_dates = series.dates[entry]
    in_period = (entry_dates >= pd.Timestamp(start)) & (entry_dates <= pd.Timestamp(end))
    t, entry, exit_ = t[in_period], entry[in_period], exit_[in_period]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = series.traded_close[exit_] / series.traded_open[entry] - 1.0
    good = np.isfinite(y)
    return {"t": t[good], "y": y[good], "a": signal[t[good]],
            "dates": series.dates[entry[good]].to_numpy()}


def _circular_placebo(obs: dict[str, np.ndarray], sign: float, observed: float,
                      draws: int, seed: int, horizon: int) -> dict[str, Any]:
    a, y = obs["a"].astype(bool), obs["y"]
    n = y.size
    rng = np.random.default_rng(seed + 1)
    lo, hi = 3 * horizon, n - 3 * horizon
    if hi <= lo or a.sum() < 2:
        return {"assessed": False, "reason": "period too short to shift the indicator"}
    null = np.empty(draws)
    for i in range(draws):
        shifted = np.roll(a, int(rng.integers(lo, hi)))
        null[i] = sign * (y[shifted].mean() - y[~shifted].mean())
    return {"assessed": True, "method": "circular shift of the indicator",
            "draws": draws, "percentile_of_observed": float(np.mean(null < observed)),
            "null_p95": float(np.percentile(null, 95))}


def _group_stats(obs: dict[str, np.ndarray], sign: float, horizon: int,
                 spec: ComparisonSpec, seed_offset: int) -> dict[str, Any]:
    a = obs["a"].astype(bool)
    nw = nw_difference(obs["t"], a, obs["y"], horizon)
    boot = month_bootstrap(_month_codes(obs["dates"]), a, obs["y"], sign,
                           spec.tests.bootstrap_resamples, spec.tests.seed + seed_offset)
    return {
        "signal_days": int(a.sum()),
        "other_days": int((~a).sum()),
        "episodes": episodes(a, horizon),
        "mean_signal_bps": float(obs["y"][a].mean() * 1e4) if a.any() else math.nan,
        "mean_other_bps": float(obs["y"][~a].mean() * 1e4) if (~a).any() else math.nan,
        "effect_bps": float(sign * nw["diff"] * 1e4),
        "nw": {"t": float(sign * nw["t"]), "lags": nw["lags"],
               "p_one_sided": _p_from_t(nw["t"], sign)},
        "bootstrap": {**boot, "effect_bps": boot["effect"] * 1e4,
                      "ci95_bps": [c * 1e4 for c in boot["ci95"]]},
        "halves_effect_bps": _halves(obs["dates"], a, obs["y"], sign),
    }


def _evaluate_market(spec: ComparisonSpec, repo: BarRepository,
                     prior: list[float], unknown: int) -> LabResult:
    design = spec.design
    assert isinstance(design, MarketTimingDesign)
    p = spec.periods
    longest = max(c.lookback * (4 if c.feature.startswith("adx") else 1) + (c.over or 0)
                  for c in design.conditions)
    start = p.discovery_start - dt.timedelta(days=int(longest * 1.6) + 30)
    end = p.oos_end + dt.timedelta(days=int(max(design.horizons) * 1.6) + 10)
    series = _index_series(repo, design, start, end)
    signal = np.ones(series.dates.size, dtype=bool)
    caches: dict[str, dict[tuple, pd.DataFrame]] = {}
    for c in design.conditions:
        assert c.symbol is not None
        cache = caches.setdefault(c.symbol, {})
        frame = _all_hold((c,), series.close[[c.symbol]], series.high[[c.symbol]],
                          series.low[[c.symbol]], cache)
        signal &= frame[:, 0]

    sign = -1.0 if design.direction == "lower" else 1.0
    per_horizon: dict[str, Any] = {}
    for k, h in enumerate(design.horizons):
        disc = _market_obs(series, design, h, p.discovery_start, p.discovery_end, signal)
        oos = _market_obs(series, design, h, p.oos_start, p.oos_end, signal)
        d_stats = _group_stats(disc, sign, h, spec, seed_offset=10 * k)
        o_stats = _group_stats(oos, sign, h, spec, seed_offset=10 * k + 5)
        placebo = _circular_placebo(disc, sign, d_stats["effect_bps"] / 1e4,
                                    spec.tests.permutation_draws, spec.tests.seed + 10 * k, h)
        per_horizon[str(h)] = {"discovery": d_stats, "out_of_sample": o_stats,
                               "placebo": placebo}

    primary = str(design.horizons[0])
    secondary_p = [per_horizon[str(h)]["discovery"]["nw"]["p_one_sided"]
                   for h in design.horizons[1:]]
    d = per_horizon[primary]["discovery"]
    mt = _multiple_testing(d["nw"]["p_one_sided"], [*prior, *secondary_p], unknown)
    base = spec.costs.round_trip_bps
    stress = spec.costs.stress_round_trip_bps
    th = spec.thresholds
    effect = d["effect_bps"]

    gates = []
    enough = (d["signal_days"] >= th.min_group_dates and d["episodes"] >= th.min_episodes)
    lo, hi = d["bootstrap"]["ci95_bps"]
    gates.append(GateResult(
        "1_better_than_the_alternative",
        enough and lo > 0,
        (f"month-bootstrap 95% CI of the predicted-direction effect [{lo:+.1f}, "
         f"{hi:+.1f}] bps; {d['signal_days']} signal days in {d['episodes']} "
         f"episodes (minimum {th.min_group_dates} days, {th.min_episodes} episodes)")
        if enough else
        (f"not assessable: {d['signal_days']} signal days in {d['episodes']} episodes, "
         f"below the minimum {th.min_group_dates} / {th.min_episodes}"),
    ))
    gates.append(GateResult(
        "2_capturable",
        True,
        (f"a long-only book acts on it by holding {design.traded} or cash; "
         f"{design.traded} is in the most liquid cost rung"),
    ))
    pl = per_horizon[primary]["placebo"]
    gates.append(GateResult(
        "3_placebo",
        bool(pl.get("assessed")) and pl["percentile_of_observed"] >= th.placebo_percentile,
        (f"observed effect beats {pl['percentile_of_observed']:.1%} of "
         f"{pl['draws']} circular shifts (need {th.placebo_percentile:.0%})")
        if pl.get("assessed") else f"not assessed: {pl.get('reason')}",
    ))
    gates.append(GateResult(
        "4_economic",
        effect - base >= th.min_net_edge_bps and effect - stress > 0,
        (f"effect {effect:+.1f} bps less a {base:g} bps switch = {effect - base:+.1f} "
         f"(need >= {th.min_net_edge_bps:g}); at {stress:g} bps stress "
         f"{effect - stress:+.1f}"),
    ))
    halves = d["halves_effect_bps"]
    halves_ok = all(math.isfinite(x) and x > 0 for x in halves)
    gates.append(GateResult(
        "5_predicted_in_advance",
        mt["adjusted_p"] <= th.alpha and halves_ok,
        (f"Holm-adjusted p {mt['adjusted_p']:.4f} over {mt['trials']} trials "
         f"(alpha {th.alpha:g}); discovery halves "
         + " / ".join(f"{x:+.1f}" for x in halves) + " bps"),
    ))
    gate_passed = all(g.passed for g in gates)
    oos = per_horizon[primary]["out_of_sample"]
    stats = {
        "primary_horizon": int(primary),
        "primary_p_one_sided": d["nw"]["p_one_sided"],
        "mean_net_bps": effect - base,
        "per_horizon": per_horizon,
        "multiple_testing": mt,
        "oos": _oos_summary(oos, spec),
    }
    caveats = [
        f"{d['signal_days']} signal days but only {d['episodes']} independent episodes "
        f"(runs separated by more than {primary} sessions) in discovery; overlapping "
        "windows make the day count overstate the evidence.",
        "The effect is a difference in the index's forward return, not a trade's "
        "excess over a benchmark; acting on it means switching between SPY and cash.",
        "Horizons other than the first are reported and counted in the Holm family "
        "but do not decide the gate.",
    ]
    counts = {"sessions": int(series.dates.size),
              "discovery_days": d["signal_days"] + d["other_days"],
              "oos_days": oos["signal_days"] + oos["other_days"]}
    return LabResult(verdict="inconclusive" if gate_passed else "reject",
                     gate_passed=gate_passed, gates=gates, stats=stats, counts=counts,
                     caveats=caveats)


def _oos_summary(oos: dict[str, Any], spec: ComparisonSpec) -> dict[str, Any]:
    effect = oos["effect_bps"]
    p = oos["bootstrap"]["p_one_sided"]
    if not math.isfinite(effect):
        sign = "not measurable"
    elif effect > 0:
        sign = "as predicted"
    else:
        sign = "opposite to the prediction"
    confirmed = math.isfinite(effect) and effect > 0 and p <= spec.tests.oos_alpha
    return {"effect_bps": effect, "sign": sign, "bootstrap_p_one_sided": p,
            "nw_p_one_sided": oos["nw"]["p_one_sided"], "confirmed": bool(confirmed),
            "oos_alpha": spec.tests.oos_alpha}


# -- arm difference -------------------------------------------------------------------


def _arm_trades(spec: ComparisonSpec, panel: Panel, start: dt.date, end: dt.date,
                benches: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[pd.DataFrame, Counter, int]:
    design = spec.design
    assert isinstance(design, ArmDifferenceDesign) and spec.universe is not None
    u = spec.universe
    dates = panel.dates
    close = pd.DataFrame(panel.adj_close, index=dates)
    high = pd.DataFrame(panel.adj_high, index=dates)
    low = pd.DataFrame(panel.adj_low, index=dates)
    cache: dict[tuple, pd.DataFrame] = {}
    entry_ok = _all_hold(design.entry, close, high, low, cache)
    in_a = _all_hold(design.arm_a.conditions, close, high, low, cache)
    in_b = _all_hold(design.arm_b.conditions, close, high, low, cache)
    if np.any(in_a & in_b & entry_ok):
        raise SpecError("arm_a and arm_b overlap; the arms must be disjoint")
    eligible = panel.eligibility(u.min_price, u.min_median_dollar_volume,
                                 u.liquidity_lookback)
    median_dv = panel.median_dollar_volume(u.liquidity_lookback)

    h = design.horizon_sessions
    last = dates.size - 1
    s_idx, cols = np.nonzero(entry_ok)
    order = np.lexsort((s_idx, cols))
    dropped: Counter = Counter()
    kept_entry: dict[int, int] = {}
    rows = []
    early_n = 0
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    for k in order:
        s, j = int(s_idx[k]), int(cols[k])
        entry, exit_ = s + 1, s + h
        if entry > last or not lo <= dates[entry] <= hi:
            continue  # outside this period; not a drop, the other period owns it
        if exit_ > last:
            dropped["horizon_beyond_data"] += 1
            continue
        if not eligible[s, j]:
            dropped["failed_raw_liquidity_floors"] += 1
            continue
        prev = kept_entry.get(j)
        gap = design.one_event_per_symbol_within
        if prev is not None and gap and entry - prev < gap:
            dropped["overlaps_previous_event_same_symbol"] += 1
            continue
        kept_entry[j] = entry  # the slot is used whichever arm the entry falls in
        arm = "a" if in_a[s, j] else "b" if in_b[s, j] else None
        if arm is None:
            dropped["entry_in_neither_arm"] += 1
            continue
        returns, early = _window_returns(panel, np.array([j]), entry, exit_)
        gross = float(returns[0])
        if not math.isfinite(gross):
            dropped["unpriced_at_entry_or_exit"] += 1
            continue
        row = {"symbol": panel.symbols[j], "session": entry, "entry_date": dates[entry],
               "arm": arm, "gross": gross, "median_dv": float(median_dv[s, j])}
        ok = True
        for name, (b_open, b_close) in benches.items():
            if not (np.isfinite(b_open[entry]) and np.isfinite(b_close[exit_])):
                ok = False
                break
            row[f"bench_{name}"] = float(b_close[exit_] / b_open[entry] - 1.0)
        if not ok:
            dropped["benchmark_unpriced"] += 1
            continue
        early_n += int(early[0])
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        base, stress = spec.costs.per_trade(frame["median_dv"].to_numpy())
        frame["cost"] = base
        frame["cost_stress"] = stress
    return frame, dropped, early_n


def _date_level(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    g = frame.groupby(["entry_date", "arm"], sort=True)
    out = g.agg(y=(column, "mean"), session=("session", "first")).reset_index()
    return out


def _arm_stats(frame: pd.DataFrame, spec: ComparisonSpec, primary: str,
               seed_offset: int) -> dict[str, Any]:
    design = spec.design
    assert isinstance(design, ArmDifferenceDesign)
    h = design.horizon_sessions
    out: dict[str, Any] = {}
    if frame.empty:
        return {"assessed": False}
    for name in design.benchmarks:
        frame[f"net_{name}"] = frame["gross"] - frame[f"bench_{name}"] - frame["cost"]
    frame["net_stress"] = frame["gross"] - frame[f"bench_{primary}"] - frame["cost_stress"]

    def diff_for(column: str) -> dict[str, Any]:
        lvl = _date_level(frame, column)
        a = (lvl["arm"] == "a").to_numpy()
        y = lvl["y"].to_numpy()
        nw = nw_difference(lvl["session"].to_numpy(), a, y, h)
        return {"lvl": lvl, "a": a, "y": y, "nw": nw}

    main = diff_for(f"net_{primary}")
    lvl, a, y = main["lvl"], main["a"], main["y"]
    boot = month_bootstrap(_month_codes(lvl["entry_date"]), a, y, 1.0,
                           spec.tests.bootstrap_resamples, spec.tests.seed + seed_offset)
    out.update({
        "assessed": True,
        "trades": {"a": int((frame["arm"] == "a").sum()), "b": int((frame["arm"] == "b").sum())},
        "dates": {"a": int(a.sum()), "b": int((~a).sum())},
        "mean_net_bps": {"a": float(y[a].mean() * 1e4) if a.any() else math.nan,
                         "b": float(y[~a].mean() * 1e4) if (~a).any() else math.nan},
        "effect_bps": float(main["nw"]["diff"] * 1e4),
        "nw": {"t": main["nw"]["t"], "lags": main["nw"]["lags"],
               "p_one_sided": _p_from_t(main["nw"]["t"], 1.0)},
        "bootstrap": {**boot, "effect_bps": boot["effect"] * 1e4,
                      "ci95_bps": [c * 1e4 for c in boot["ci95"]]},
        "halves_effect_bps": _halves(lvl["entry_date"].to_numpy(), a, y, 1.0),
        "by_benchmark_effect_bps": {
            name: float(diff_for(f"net_{name}")["nw"]["diff"] * 1e4)
            for name in design.benchmarks
        },
        "stress_effect_bps": float(diff_for("net_stress")["nw"]["diff"] * 1e4),
        "gross_effect_bps": float(diff_for("gross")["nw"]["diff"] * 1e4),
        "mean_cost_bps": {"a": float(frame.loc[frame.arm == "a", "cost"].mean() * 1e4),
                          "b": float(frame.loc[frame.arm == "b", "cost"].mean() * 1e4)},
        "max_abs_gross": float(frame["gross"].abs().max()),
        "episodes": {"a": int(lvl.loc[a, "session"].nunique()),
                     "b": int(lvl.loc[~a, "session"].nunique())},
    })
    return out


def _label_placebo(frame: pd.DataFrame, primary: str, observed: float, draws: int,
                   seed: int) -> dict[str, Any]:
    """Shuffle arm labels among entries in the same calendar month."""
    y = (frame["gross"] - frame[f"bench_{primary}"] - frame["cost"]).to_numpy()
    arm = (frame["arm"] == "a").to_numpy()
    dates = frame["entry_date"].to_numpy()
    month = _month_codes(dates)
    date_code = np.unique(dates, return_inverse=True)[1]
    n_dates = int(date_code.max()) + 1
    groups = [np.flatnonzero(month == m) for m in np.unique(month)]
    rng = np.random.default_rng(seed + 1)

    def statistic(labels: np.ndarray) -> float:
        out = []
        for flag in (labels, ~labels):
            s = np.bincount(date_code[flag], weights=y[flag], minlength=n_dates)
            n = np.bincount(date_code[flag], minlength=n_dates)
            has = n > 0
            out.append((s[has] / n[has]).mean() if has.any() else math.nan)
        return float(out[0] - out[1])

    null = np.empty(draws)
    for i in range(draws):
        labels = arm.copy()
        for g in groups:
            labels[g] = labels[rng.permutation(g)]
        null[i] = statistic(labels)
    null = null[np.isfinite(null)]
    return {"assessed": null.size > 0, "method": "arm labels shuffled within month",
            "draws": int(null.size),
            "percentile_of_observed": float(np.mean(null < observed)) if null.size else 0.0,
            "null_p95": float(np.percentile(null, 95)) if null.size else math.nan}


def _evaluate_arms(spec: ComparisonSpec, repo: BarRepository,
                   prior: list[float], unknown: int) -> LabResult:
    design = spec.design
    assert isinstance(design, ArmDifferenceDesign) and spec.universe is not None
    u = spec.universe
    p = spec.periods
    primary = design.benchmarks[0]
    longest = max(max(c.lookback * (4 if c.feature.startswith("adx") else 1) + (c.over or 0)
                      for c in [*design.entry, *design.arm_a.conditions,
                                *design.arm_b.conditions]),
                  u.liquidity_lookback)
    symbols = [s for s in repo.symbols() if s not in design.benchmarks]

    results: dict[str, Any] = {}
    frames: dict[str, pd.DataFrame] = {}
    meta: dict[str, Any] = {}
    for label, (start, end) in {"discovery": (p.discovery_start, p.discovery_end),
                                "out_of_sample": (p.oos_start, p.oos_end)}.items():
        w_start = start - dt.timedelta(days=int(longest * 1.6) + 30)
        w_end = end + dt.timedelta(days=int(design.horizon_sessions * 1.6) + 10)
        panel = load_panel(repo, symbols=symbols, benchmark=primary, start=w_start,
                           end=w_end, min_price=u.min_price, high_low=True)
        benches = {primary: (panel.bench_open, panel.bench_close)}
        for b in design.benchmarks[1:]:
            got = _frames(repo, b, w_start, w_end)
            if got is None:
                raise PanelError(f"benchmark {b} has no bars between {w_start} and {w_end}")
            adj = got[1]
            s_open = pd.Series(adj["open"].to_numpy(float), index=pd.to_datetime(adj["date"]))
            s_close = pd.Series(adj["close"].to_numpy(float), index=pd.to_datetime(adj["date"]))
            benches[b] = (s_open.reindex(panel.dates).to_numpy(),
                          s_close.reindex(panel.dates).to_numpy())
        frame, dropped, early = _arm_trades(spec, panel, start, end, benches)
        frames[label] = frame
        results[label] = _arm_stats(frame, spec, primary,
                                    seed_offset=0 if label == "discovery" else 5)
        meta[label] = {"panel_symbols": len(panel.symbols),
                       "dropped": {k: v for k, v in dropped.items() if v},
                       "exited_early": early, "skipped": panel.skipped}
        del panel

    d = results["discovery"]
    th = spec.thresholds
    if not d.get("assessed"):
        gates = [GateResult(f"{i}_{name}", False, "not assessable: no trades")
                 for i, name in enumerate(("better_than_the_alternative", "capturable",
                                           "placebo", "economic", "predicted_in_advance"), 1)]
        return LabResult("reject", False, gates, {"primary_p_one_sided": 1.0},
                         {"discovery": meta.get("discovery")}, ["no trades in discovery"])

    if d["max_abs_gross"] > SPLIT_BUG_CANARY:
        untrustworthy = True
    else:
        untrustworthy = False
    mt = _multiple_testing(d["nw"]["p_one_sided"], prior, unknown)
    placebo = _label_placebo(frames["discovery"], primary, d["effect_bps"] / 1e4,
                             spec.tests.permutation_draws, spec.tests.seed)
    enough = min(d["dates"].values()) >= th.min_group_dates
    lo, hi = d["bootstrap"]["ci95_bps"]
    effect = d["effect_bps"]
    gates = [
        GateResult(
            "1_better_than_the_alternative",
            enough and lo > 0,
            (f"month-bootstrap 95% CI of {design.arm_a.name} minus {design.arm_b.name} "
             f"[{lo:+.1f}, {hi:+.1f}] bps net vs {primary}; dates "
             f"{d['dates']['a']} / {d['dates']['b']} (minimum {th.min_group_dates} each)")
            if enough else
            (f"not assessable: {d['dates']['a']} / {d['dates']['b']} entry dates, "
             f"below the minimum {th.min_group_dates} per arm"),
        ),
        GateResult(
            "2_capturable",
            True,
            (f"long-only entries at the next open in names with raw close >= "
             f"${u.min_price:g} and median dollar volume >= "
             f"${u.min_median_dollar_volume / 1e6:g}M; each trade charged its ADV rung"),
        ),
        GateResult(
            "3_placebo",
            bool(placebo["assessed"])
            and placebo["percentile_of_observed"] >= th.placebo_percentile,
            (f"observed difference beats {placebo['percentile_of_observed']:.1%} of "
             f"{placebo['draws']} within-month label shuffles "
             f"(need {th.placebo_percentile:.0%})"),
        ),
        GateResult(
            "4_economic",
            effect >= th.min_net_edge_bps and d["stress_effect_bps"] > 0,
            (f"net difference {effect:+.1f} bps (need >= {th.min_net_edge_bps:g}); "
             f"at stress costs {d['stress_effect_bps']:+.1f}"),
        ),
    ]
    halves = d["halves_effect_bps"]
    halves_ok = all(math.isfinite(x) and x > 0 for x in halves)
    bench_ok = all(v > 0 for v in d["by_benchmark_effect_bps"].values())
    gates.append(GateResult(
        "5_predicted_in_advance",
        mt["adjusted_p"] <= th.alpha and halves_ok and bench_ok,
        (f"Holm-adjusted p {mt['adjusted_p']:.4f} over {mt['trials']} trials "
         f"(alpha {th.alpha:g}); halves "
         + " / ".join(f"{x:+.1f}" for x in halves) + " bps; by benchmark "
         + ", ".join(f"{k} {v:+.1f}" for k, v in d["by_benchmark_effect_bps"].items())
         + " bps"),
    ))
    gate_passed = all(g.passed for g in gates) and not untrustworthy
    if untrustworthy:
        verdict = "untrustworthy"
    else:
        verdict = "inconclusive" if gate_passed else "reject"
    oos = results["out_of_sample"]
    stats = {
        "primary_p_one_sided": d["nw"]["p_one_sided"],
        "mean_net_bps": effect,
        "discovery": d,
        "out_of_sample_detail": oos,
        "placebo": placebo,
        "multiple_testing": mt,
        "oos": _oos_summary(oos, spec) if oos.get("assessed") else
               {"sign": "not measurable", "confirmed": False},
    }
    caveats = [
        "The universe is every name in the store. On the Mac that is the EODHD cache "
        "kept from the insider studies: names that had an insider buy at some point, "
        "delisted ones included. That is a convenience sample, not the market; the "
        "arm difference is less exposed to it than a level would be, since both arms "
        "come from the same names.",
        f"{meta['discovery']['exited_early']} discovery trades exited at a last print "
        "before the planned exit (delisting, or the end of a cached segment).",
    ]
    if untrustworthy:
        caveats.insert(0, f"a gross return of {d['max_abs_gross']:.0%} tripped the "
                          "split-bug canary; nothing here should be believed")
    return LabResult(verdict=verdict, gate_passed=gate_passed, gates=gates, stats=stats,
                     counts=meta, caveats=caveats)


# -- entry points -------------------------------------------------------------------------


def evaluate_comparison(spec: ComparisonSpec, repo: BarRepository, *,
                        prior_p_values: list[float], unknown_prior_trials: int) -> LabResult:
    if isinstance(spec.design, MarketTimingDesign):
        return _evaluate_market(spec, repo, prior_p_values, unknown_prior_trials)
    return _evaluate_arms(spec, repo, prior_p_values, unknown_prior_trials)


def wisdom_mark(result: LabResult) -> str:
    """The trading-wisdom status this result supports, by the frozen rule.

    tested_failed: the discovery gate failed AND out-of-sample did not confirm.
    tested_mixed:  exactly one of the two held, or both held (a pass is still
                   not adoption, so the bank never says more than "mixed").
    """
    oos_confirmed = bool((result.stats.get("oos") or {}).get("confirmed"))
    if result.verdict == "untrustworthy":
        return "untested (run untrustworthy)"
    if not result.gate_passed and not oos_confirmed:
        return "tested_failed"
    return "tested_mixed"
