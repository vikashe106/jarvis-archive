"""The signal lab: pre-registered hypotheses, tested on a schedule, never traded.

A hypothesis is a YAML spec written before any data is read (`spec.py`). The
lab registers it in `hypothesis_registry.jsonl` with a hash of its contents,
refuses to run it if the file changes afterwards, evaluates it once against
survivorship-complete daily bars (`data.py`, `signals.py`, `evaluate.py`), and
appends one entry per run to `research_ledger.jsonl` (`runner.py`).

What it cannot do is as deliberate as what it does:

- It imports nothing from the execution, broker or APEX layers, and
  `tests/safety/test_signal_lab_cannot_trade.py` asserts that over the full
  import closure, not just the source text.
- It never writes `strategy_registry.yaml`. A spec that passes every gate earns
  a ledger entry saying so, and adoption stays a human edit. A spec is allowed
  to be drafted by a language model; it is never allowed to promote itself.
- It caps how many new hypotheses can be registered per week, because every
  extra trial raises the bar for every result that follows it.
"""

from jarvis.research.signal_lab.spec import SignalSpec, SpecError, load_spec

__all__ = ["SignalSpec", "SpecError", "load_spec"]
