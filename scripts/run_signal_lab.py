"""The signal lab: pre-registered hypothesis tests. Research only; cannot trade.

    python scripts/run_signal_lab.py check hypotheses/SL-....yaml   # validate, print hashes; reads no data
    python scripts/run_signal_lab.py register hypotheses/SL-....yaml
    python scripts/run_signal_lab.py run hypotheses/SL-....yaml [--no-record]
    python scripts/run_signal_lab.py nightly [--max-new N] [--no-record]
    python scripts/run_signal_lab.py status

`nightly` is what the scheduler's `signal_lab` job runs after the close: it
registers new specs in hypotheses/ (at most MAX_NEW_HYPOTHESES_PER_WEEK per
rolling week; --max-new may only lower that), runs the registered ones that
have no result yet, appends one research_ledger.jsonl entry per run, and writes
plain-text reports under <data root>/research/signal_lab/.

--no-record reproduces a run without writing the ledger or the registry, for
checking that a recorded result is deterministic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.research.hypothesis_registry import HypothesisRegistry
from jarvis.research.signal_lab.compare import load_lab_spec
from jarvis.research.signal_lab.data import PanelError
from jarvis.research.signal_lab.runner import (
    LabError,
    LabPaths,
    effective_cap,
    nightly,
    register,
    run_spec,
    status,
)
from jarvis.research.signal_lab.spec import SpecError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "register", "run"):
        p = sub.add_parser(name)
        p.add_argument("spec", type=Path)
        if name == "run":
            p.add_argument("--no-record", action="store_true")
        if name == "register":
            p.add_argument("--max-new", type=int, default=None)
    p = sub.add_parser("nightly")
    p.add_argument("--max-new", type=int, default=None,
                   help="lower the weekly cap for this pass (cannot raise it)")
    p.add_argument("--no-record", action="store_true")
    sub.add_parser("status")
    args = parser.parse_args(argv)

    paths = LabPaths.default()
    try:
        if args.command == "status":
            print(status(paths))
            return 0
        if args.command == "nightly":
            print(nightly(paths, cap=args.max_new, record=not args.no_record), end="")
            return 0
        spec = load_lab_spec(args.spec)
        if args.command == "check":
            print(f"{spec.id}: valid")
            print(f"  spec hash       {spec.spec_hash}")
            print(f"  behaviour hash  {spec.behaviour_hash}")
            print(f"  family          {spec.feature_family}")
            return 0
        if args.command == "register":
            h = register(spec, HypothesisRegistry(paths.registry),
                         cap=effective_cap(args.max_new))
            print(f"{spec.id} registered as {h.hypothesis_id} ({h.status})")
            return 0
        outcome = run_spec(spec, paths, record=not args.no_record)
        print(outcome.report)
        return 0
    except (SpecError, LabError, PanelError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
