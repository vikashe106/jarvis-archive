"""Cash, corporate action, horizon and common-sample checks on small local paths."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.factor_model import FACTOR_NAMES, FactorSet, attribute
from jarvis.research.swing_book import COST_PER_SIDE, MissingMark, PriceHistory, simulate
from jarvis.storage.bars import split_adjust
from scripts.attribute_swing_trend import daily_returns
from scripts.neutralised_swing_test import run_portfolio

DAYS = [dt.date(2026, 12, n) for n in range(14, 19)]


def bars():
    return pd.DataFrame({"date": DAYS, "open": [11., 100, 110, 100, 100],
                         "close": [50., 105, 9, 100, 100], "split_factor": 1., "div_cash": 0.})


def run(frame, horizon=1):
    frame["adj_close"] = split_adjust(frame)
    panel = pd.DataFrame({"date": DAYS, "symbol": ["A", "B", "B", "B", "B"]})
    history = PriceHistory(DAYS, lambda name: frame if name == "A" else pytest.fail("unselected symbol"))
    return simulate(panel, lambda g: pd.Index(g.symbol[g.symbol == "A"]), horizon, prices=history)


def test_next_open_both_legs_and_costs_on_execution_dates_after_universe_exit():
    book = run(bars())
    assert book.dates == DAYS[1:]
    assert book.gross == pytest.approx([.05, 110 / 105 - 1, 0., 0.])
    assert np.prod(1 + book.gross) == pytest.approx(1.10)
    c = COST_PER_SIDE
    assert np.prod(1 + book.net) == pytest.approx(1.10 * (1 - c) / (1 + c))
    assert book.entries == book.exits == 1


def test_split_ex_dividend_and_idle_cash():
    frame = bars()
    frame.loc[1, "div_cash"] = 20  # no entitlement on entry
    frame.loc[2, ["open", "close", "split_factor", "div_cash"]] = [50, 52, 2, 1]
    frame.loc[3, ["open", "div_cash"]] = [55, 1]
    book = run(frame, 2)
    assert book.gross[0] == pytest.approx(.025)
    # Half in cash. Two shares exit at 55 with two $1 distributions per share.
    assert np.prod(1 + book.gross) == pytest.approx(1.07)
    assert np.prod(1 + book.net) == pytest.approx(.5 + .5 * (1.1 * (1 - COST_PER_SIDE) + .04)
                                                  / (1 + COST_PER_SIDE))


@pytest.mark.parametrize("i,column", [(1, "open"), (1, "close"), (2, "open")])
def test_missing_mark_stops_publication(i, column):
    frame = bars()
    frame.loc[i, column] = np.nan
    with pytest.raises(MissingMark, match="Unresolved holding A"):
        run(frame)


def test_fixed_shares_do_not_rebalance_and_cash_is_never_levered():
    frames = {s: bars() for s in "AB"}
    for frame in frames.values():
        frame["open"] = frame["close"] = frame["adj_close"] = 100.
    frames["A"].loc[1, ["close", "adj_close"]] = 200.
    panel = pd.DataFrame({"date": DAYS, "symbol": "A"})
    result = simulate(panel, lambda g: pd.Index(["A", "B"]), 2,
                      prices=PriceHistory(DAYS, frames.get))
    # The doubled stock returns to par. Rebalancing before the reversal invents a gain.
    assert result.gross[:2] == pytest.approx([.25, -.2])
    assert np.prod(1 + result.gross) == pytest.approx(1.)
    assert result.open_cohorts == 2


def test_both_scripts_use_the_same_gross_to_net_ledger():
    names = [f"T{i}" for i in range(50)]
    panel = pd.DataFrame([(d, s, float(i)) for d in DAYS for i, s in enumerate(names)],
                         columns=["date", "symbol", "score"])
    frame = bars()
    frame["adj_close"] = frame.close
    history = PriceHistory(DAYS, lambda _: frame)
    dates, net, _ = daily_returns(panel, "score", 2, .2, True, prices=history)
    same, other = run_portfolio(panel, "score", 2, .2, None, 0, prices=history)
    assert same == dates
    assert net == pytest.approx(other)


def test_required_schema_and_matched_sample():
    rng = np.random.default_rng(2)
    days = list(pd.date_range("2024-01-01", periods=80).date)
    frame = pd.DataFrame(rng.normal(0, .01, (80, 7)), index=days, columns=[*FACTOR_NAMES, "RF"])
    y = rng.normal(0, .01, 80)
    for column in ["Mom", "RF"]:
        with pytest.raises(ValueError, match="Missing required"):
            attribute(y, days, FactorSet(frame.drop(columns=column)))
    result = attribute(y, days, FactorSet(frame.drop(columns="RF")), returns_are_excess=True)
    assert result.n_observations == 80
    with pytest.raises(ValueError, match="duplicate"):
        attribute(y, days, FactorSet(pd.concat([frame, frame.iloc[:1]])))
    with pytest.raises(ValueError, match="duplicate"):
        attribute(y, [days[0], *days[:-1]], FactorSet(frame))
    frame.loc[days[10], "RF"] = np.inf
    result = attribute(y, days, FactorSet(frame.iloc[:-2]))
    assert result.n_observations == 77
    assert result.mean_return == pytest.approx(np.delete(y[:-2], 10).mean())
    assert "1 interior, 2 trailing" in result.render()
    assert result.matched_dates[-1] == days[-3]
    assert "alpha 95%" not in attribute(y[:15], days[:15], FactorSet(frame)).render()
