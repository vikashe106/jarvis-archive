"""Read the curated claims file and report what can be tested.

Reports. It registers nothing: turning a claim into a PRE_REGISTERED hypothesis
needs a falsifier written by hand, and this script deliberately cannot supply
one. A falsifier generated from the claim it is meant to test is not a
falsifier, and producing a plausible-sounding one automatically would make that
failure invisible -- which is the whole reason `to_hypothesis` refuses an empty
prediction.

So the output is a reading list with reasons, and the operator writes the
falsifier for anything worth testing.

Usage:

    .\\.venv\\Scripts\\python.exe scripts\\triage_commentary.py
    .\\.venv\\Scripts\\python.exe scripts\\triage_commentary.py --file other.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.research.commentary import (  # noqa: E402
    CLAIMS_PATH,
    ClaimKind,
    read_claims,
    render_triage,
    testability,
    triage,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="", help="claims YAML; defaults to the repo's")
    args = parser.parse_args()

    path = Path(args.file) if args.file else CLAIMS_PATH
    claims = read_claims(path)
    if not claims:
        print(f"no claims in {path}")
        print("(a missing or empty file is the normal state, not an error)")
        return 0

    print(render_triage(claims))

    admitted = triage(claims)[ClaimKind.EMPIRICAL.value]
    if not admitted:
        print("\nNothing here is testable as written.")
        return 0

    print("\n" + "=" * 70)
    print("TESTABLE -- each needs a falsifier written BEFORE it is tested")
    print("=" * 70)
    for claim in admitted:
        print(f"\n  [{claim.claim_id}] {claim.text}")
        print(f"      {claim.source_tier.value}: {claim.source}"
              f"{f' ({claim.author})' if claim.author else ''}")
        print(f"      entities: {', '.join(claim.entities) or 'none'}")
        print("      falsifier: NOT WRITTEN. Supply it to to_hypothesis(); this")
        print("                 script will not generate one, because a")
        print("                 falsifier derived from its own claim cannot fail.")

    # A reminder rather than a step, because the step is a human one.
    print(f"\n{len(admitted)} of {len(claims)} claims are testable as written.")
    print("Nothing has been registered. A claim becomes a hypothesis only when")
    print("someone writes its falsifier first, and then it climbs the same")
    print("evidence tiers as every other idea.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
