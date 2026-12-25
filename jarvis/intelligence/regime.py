"""Market regime classification.

Deliberately a small deterministic rule set, not a model. Three reasons.

**It has to be beaten before anything complex is worth building.** A hidden
Markov model or a clustering approach is only justified if it outperforms an
interpretable classifier out of sample after costs, and the honest baseline for
"is the market risk-on" is roughly "is the index above its own trend and is
volatility normal". The `TrendFollowingBenchmark` result -- which cut return by
three quarters *and* worsened drawdown -- is a standing warning that regime
conditioning is not free.

**A regime label must be explicable.** When JARVIS declines to trade, the
operator needs to know why, and "the classifier said so" is not an answer.
Every label here comes with the rules that produced it.

**Errors cluster exactly when it matters.** A regime estimate is least reliable
at turning points, which is when it is being relied on most. That is why
`RegimeState.exposure_multiplier` can only ever shrink exposure, never lever it,
and why an unclassifiable market blocks new risk rather than defaulting to
permissive.

Inputs are point-in-time by construction: every series is read strictly before
the decision timestamp, and macro series use ALFRED vintages, because 2020-Q1
real GDP reads 19,010 as known then against 20,709 as revised now.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from jarvis.core.clock import utc_now
from jarvis.core.enums import DataType, Provider, RegimeLabel
from jarvis.core.provenance import Provenance
from jarvis.core.regime import RegimeObservations, RegimeState

# Instruments the classifier reads. Cross-asset by design: an equity-only view
# cannot distinguish a rotation from a broad de-risking.
BENCHMARK = "SPY"
GROWTH = "QQQ"
SMALL_CAP = "IWM"
DEFENSIVE = ("XLP", "XLU", "XLV")
CYCLICAL = ("XLY", "XLK", "XLI", "XLF")
SAFE_HAVEN = ("TLT", "GLD")


@dataclass(frozen=True)
class RegimeThresholds:
    """Cut-points for the deterministic classifier.

    Round numbers on purpose. Tuning these against realised returns would fit
    the classifier to the sample and produce a regime engine that only worked in
    the past -- and the multiple-testing correction that would then be required
    is not worth what regime conditioning buys.
    """

    trend_window: int = 200
    medium_window: int = 50
    vol_window: int = 20

    # Realised annualised volatility bands.
    calm_vol: Decimal = Decimal("0.12")
    elevated_vol: Decimal = Decimal("0.20")
    crisis_vol: Decimal = Decimal("0.35")

    # Drawdown from the trailing peak.
    correction_drawdown: Decimal = Decimal("-0.10")
    crisis_drawdown: Decimal = Decimal("-0.20")

    # Breadth: share of tracked sectors above their own medium-term average.
    strong_breadth: Decimal = Decimal("0.70")
    weak_breadth: Decimal = Decimal("0.35")

    # Minimum share of inputs present before a label is trusted.
    min_completeness: float = 0.5


class DeterministicRegimeClassifier:
    """Classifies market regime from price history alone.

    Price-only by design for the first version: prices are available
    point-in-time without vintage complications, and a classifier that cannot
    beat the benchmark on price alone will not be rescued by adding macro.
    """

    version = "deterministic-v1"

    def __init__(self, thresholds: RegimeThresholds | None = None) -> None:
        self.thresholds = thresholds or RegimeThresholds()

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _history(
        panel: dict[str, pd.DataFrame], symbol: str, as_of: dt.date, lookback: int
    ) -> pd.Series | None:
        """Closes strictly before `as_of`. Never includes the decision day."""
        frame = panel.get(symbol)
        if frame is None or frame.empty:
            return None
        past = frame[frame["date"] < as_of]
        if len(past) < lookback:
            return None
        closes = past["adj_close"] if "adj_close" in past else past["close"]
        return closes.tail(lookback).astype("float64")

    @staticmethod
    def _trailing_return(series: pd.Series | None, days: int) -> Decimal | None:
        if series is None or len(series) < days + 1:
            return None
        start, end = float(series.iloc[-(days + 1)]), float(series.iloc[-1])
        return None if start <= 0 else Decimal(str(end / start - 1.0))

    @staticmethod
    def _realized_vol(series: pd.Series | None, window: int) -> Decimal | None:
        if series is None or len(series) < window + 1:
            return None
        returns = series.pct_change().dropna().tail(window)
        if len(returns) < window // 2:
            return None
        return Decimal(str(float(returns.std(ddof=1) * (252**0.5))))

    @staticmethod
    def _drawdown(series: pd.Series | None) -> Decimal | None:
        if series is None or series.empty:
            return None
        peak = float(series.max())
        return None if peak <= 0 else Decimal(str(float(series.iloc[-1]) / peak - 1.0))

    def _breadth(
        self, panel: dict[str, pd.DataFrame], as_of: dt.date
    ) -> Decimal | None:
        """Share of tracked sectors above their own medium-term average.

        Breadth separates a genuine advance from an index carried by a handful
        of names -- the distinction that matters most for a long-only system
        that cannot own only the winners.
        """
        window = self.thresholds.medium_window
        above = total = 0
        for symbol in (*DEFENSIVE, *CYCLICAL):
            series = self._history(panel, symbol, as_of, window)
            if series is None:
                continue
            total += 1
            if float(series.iloc[-1]) > float(series.mean()):
                above += 1
        return None if total < 4 else Decimal(str(above / total))

    # -- classification ----------------------------------------------------

    def observe(
        self, panel: dict[str, pd.DataFrame], as_of: dt.date
    ) -> RegimeObservations:
        as_of_dt = dt.datetime.combine(as_of, dt.time(0, 0), tzinfo=dt.UTC)
        long_history = self._history(
            panel, BENCHMARK, as_of, self.thresholds.trend_window
        )

        return RegimeObservations(
            provenance=Provenance(
                provider=Provider.INTERNAL,
                data_type=DataType.BAR_DAILY,
                event_time=as_of_dt,
                retrieval_time=utc_now(),
            ),
            as_of=as_of_dt,
            spy_return_5d=self._trailing_return(long_history, 5),
            spy_return_20d=self._trailing_return(long_history, 20),
            spy_above_200dma=(
                None
                if long_history is None
                else bool(float(long_history.iloc[-1]) > float(long_history.mean()))
            ),
            qqq_return_20d=self._trailing_return(
                self._history(panel, GROWTH, as_of, 60), 20
            ),
            iwm_return_20d=self._trailing_return(
                self._history(panel, SMALL_CAP, as_of, 60), 20
            ),
            realized_vol_20d=self._realized_vol(
                long_history, self.thresholds.vol_window
            ),
            breadth_pct_above_50dma=self._breadth(panel, as_of),
        )

    def classify(
        self, panel: dict[str, pd.DataFrame], as_of: dt.date
    ) -> RegimeState:
        """Assign a regime label with the reasoning that produced it."""
        observations = self.observe(panel, as_of)
        thresholds = self.thresholds
        as_of_dt = observations.as_of

        def unknown(reason: str) -> RegimeState:
            return RegimeState(
                provenance=observations.provenance,
                label=RegimeLabel.UNKNOWN,
                as_of=as_of_dt,
                confidence=Decimal("0"),
                observations=observations,
                classifier_version=self.version,
                rationale=(reason,),
            )

        if observations.completeness < thresholds.min_completeness:
            return unknown(
                f"only {observations.completeness:.0%} of inputs available; "
                "a regime call on partial data is a guess"
            )

        long_history = self._history(
            panel, BENCHMARK, as_of, thresholds.trend_window
        )
        volatility = observations.realized_vol_20d
        drawdown = self._drawdown(long_history)
        above_trend = observations.spy_above_200dma
        breadth = observations.breadth_pct_above_50dma
        momentum = observations.spy_return_20d

        if volatility is None or above_trend is None:
            return unknown("benchmark trend or volatility unavailable")

        rationale: list[str] = [
            f"20d realised vol {volatility:.1%}",
            f"{'above' if above_trend else 'below'} {thresholds.trend_window}d average",
        ]
        if drawdown is not None:
            rationale.append(f"drawdown from peak {drawdown:.1%}")
        if breadth is not None:
            rationale.append(f"breadth {breadth:.0%} of sectors above trend")
        if momentum is not None:
            rationale.append(f"20d return {momentum:.1%}")

        # Crisis first: a violent tape overrides everything else, because the
        # cost of being wrong about it is asymmetric.
        if volatility >= thresholds.crisis_vol or (
            drawdown is not None and drawdown <= thresholds.crisis_drawdown
        ):
            label = RegimeLabel.CRISIS
            confidence = Decimal("0.9")
        elif not above_trend and (
            volatility >= thresholds.elevated_vol
            or (drawdown is not None and drawdown <= thresholds.correction_drawdown)
        ):
            label = RegimeLabel.RISK_OFF
            confidence = Decimal("0.75")
        elif not above_trend:
            # Below trend but calm: indecision, not a crash.
            label = RegimeLabel.CHOPPY
            confidence = Decimal("0.6")
        elif volatility >= thresholds.elevated_vol:
            # Above trend but volatile: an advance that is not resting easily.
            label = RegimeLabel.CHOPPY
            confidence = Decimal("0.6")
        elif (
            volatility <= thresholds.calm_vol
            and breadth is not None
            and breadth >= thresholds.strong_breadth
            and momentum is not None
            and momentum > 0
        ):
            label = RegimeLabel.STRONG_RISK_ON
            confidence = Decimal("0.85")
        elif breadth is not None and breadth <= thresholds.weak_breadth:
            # Index up, most sectors are not: a narrow advance a long-only
            # system is unlikely to capture.
            label = RegimeLabel.NEUTRAL
            confidence = Decimal("0.6")
            rationale.append("advance is narrow; participation is poor")
        else:
            label = RegimeLabel.RISK_ON
            confidence = Decimal("0.75")

        return RegimeState(
            provenance=observations.provenance,
            label=label,
            as_of=as_of_dt,
            confidence=confidence,
            observations=observations,
            classifier_version=self.version,
            rationale=tuple(rationale),
        )

    def history(
        self, panel: dict[str, pd.DataFrame], dates: list[dt.date]
    ) -> pd.DataFrame:
        """Classify a series of dates, for inspecting regime over time."""
        rows = []
        for date in dates:
            state = self.classify(panel, date)
            rows.append(
                {
                    "date": date,
                    "label": str(state.label),
                    "confidence": float(state.confidence),
                    "multiplier": float(state.exposure_multiplier),
                    "vol": (
                        float(state.observations.realized_vol_20d)
                        if state.observations and state.observations.realized_vol_20d
                        else None
                    ),
                    "breadth": (
                        float(state.observations.breadth_pct_above_50dma)
                        if state.observations
                        and state.observations.breadth_pct_above_50dma
                        else None
                    ),
                }
            )
        return pd.DataFrame(rows)
