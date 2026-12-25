"""APEX: the position-taking layer.

JARVIS answered "is there an edge in this data" and the answer, across 20
pre-registered trials, was no. APEX asks a different question -- given a book,
a conviction ranking and an explicitly assumed edge, how much of each thing
should be held -- and that question has defensible answers even where the first
one did not.

The split is deliberate and load-bearing:

  `greeks`      Black-Scholes, implied volatility, and what options price
  `conviction`  evidence -> a decomposed score, never an expected return
  `leverage`    what leverage costs, derivable from volatility alone
  `sizing`      conviction -> dollars, with the edge assumption named out loud
  `sleeves`     the core/opportunity structure and its drift bands
  `exits`       where a stop and a target belong, ratchet-only
  `holdings`    valuing and judging what is already owned

Nothing here estimates an expected return. Where one is needed it is supplied
by the operator as `max_assumed_edge` and carried, visibly, into every number
that depends on it.
"""

from __future__ import annotations

from jarvis.apex import (
    conviction,
    exits,
    greeks,
    holdings,
    leverage,
    sizing,
    sleeves,
)
from jarvis.apex.conviction import ConvictionScore, score
from jarvis.apex.exits import ExitLevels, ExitPolicy, plan_exit
from jarvis.apex.holdings import HoldingReview, review_positions
from jarvis.apex.sizing import PositionSize, SizingPolicy, size_book, size_position
from jarvis.apex.sleeves import Holding, SleevePolicy, review

__all__ = [
    "ConvictionScore",
    "ExitLevels",
    "ExitPolicy",
    "Holding",
    "HoldingReview",
    "PositionSize",
    "SizingPolicy",
    "SleevePolicy",
    "conviction",
    "exits",
    "greeks",
    "holdings",
    "leverage",
    "plan_exit",
    "review",
    "review_positions",
    "score",
    "size_book",
    "size_position",
    "sizing",
    "sleeves",
]
