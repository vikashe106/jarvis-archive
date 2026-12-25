"""The closed list of broker classes PAPER mode may submit to.

`ExecutionEngine` checks a paper submitter's TYPE against this tuple (and its
`is_paper_venue` flag, which each class sets only after verifying that its keys
reach a paper account and nothing else). It is a list of concrete classes on
purpose: an object cannot qualify by growing an `is_paper_venue` attribute.

Adding a class here is a code change a human reviews, and the class must prove
in its own constructor that it can reach only simulated money.
"""

from __future__ import annotations

__all__ = ["paper_venue_types"]


def paper_venue_types() -> tuple[type, ...]:
    from jarvis.providers.broker.alpaca_paper import AlpacaPaperBroker
    from jarvis.providers.broker.webull_paper import WebullPaperBroker

    return (WebullPaperBroker, AlpacaPaperBroker)
