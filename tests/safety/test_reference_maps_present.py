"""The reference maps a risk limit needs must actually be in the repository.

Three concentration limits bind on data rather than on arithmetic alone: the
sector map, the correlation clusters, and the betas. Every one of them degrades
*permissively* when its file is missing -- sectors fall back to UNKNOWN, betas
to an assumed 1.0, clusters to singletons -- so an absent file does not raise,
it quietly stops refusing.

That is the same failure this session spent its time removing, one layer out:
not a limit nothing reads, but a limit whose input nobody shipped. These files
were untracked when the limits that read them were committed, so the tests
covering those limits would have passed here and failed on a fresh clone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REFERENCE = Path("data/reference")


def _universe_snapshots() -> list[str]:
    """Liquid-universe snapshots are DATA, not tracked files. A worktree (where
    the paper tasks run) has no data/ of its own, so look in, in order: this
    checkout, $JARVIS_DATA_ROOT, then the main checkout that owns the git dir.
    Never skipped: if none has a snapshot the coverage checks fail, as before."""
    import glob
    import os
    import subprocess

    roots = [Path("data")]
    if os.environ.get("JARVIS_DATA_ROOT"):
        roots.append(Path(os.environ["JARVIS_DATA_ROOT"]))
    try:
        common = subprocess.run(["git", "rev-parse", "--git-common-dir"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
        if common:
            roots.append(Path(common).resolve().parent / "data")
    except (OSError, subprocess.SubprocessError):
        pass
    for root in roots:
        found = sorted(glob.glob(str(root / "reference/liquid_universe/*.parquet")))
        if found:
            return found
    return []

REQUIRED = {
    "sectors.json": "max_sector_pct and max_industry_pct",
    "correlation_clusters.json": "max_correlation_cluster_pct",
    "betas.json": "max_portfolio_beta",
}


@pytest.mark.parametrize("filename,limit", sorted(REQUIRED.items()))
def test_the_map_a_limit_binds_on_is_present(filename: str, limit: str) -> None:
    path = REFERENCE / filename
    assert path.exists(), (
        f"{filename} is missing, so {limit} silently stops refusing. "
        "It is built offline; see scripts/ for the builder."
    )
    assert path.stat().st_size > 1024


@pytest.mark.parametrize("filename", sorted(REQUIRED))
def test_the_map_parses(filename: str) -> None:
    raw = json.loads((REFERENCE / filename).read_text(encoding="utf-8"))
    assert isinstance(raw, dict) and raw


def test_the_maps_cover_the_liquid_universe() -> None:
    """A file that exists but covers nothing would pass the checks above."""

    import pandas as pd

    from jarvis.risk.beta import beta_store
    from jarvis.risk.clusters import cluster_store

    snapshots = _universe_snapshots()
    assert snapshots, "no liquid universe snapshot"
    frame = pd.read_parquet(snapshots[-1])
    universe = {
        str(s).strip().upper()
        for s in frame.loc[frame["passed"], "symbol"].dropna()
    }

    covered_betas = sum(1 for s in universe if beta_store().get(s) is not None)
    covered_clusters = sum(1 for s in universe if cluster_store().get(s) is not None)
    assert covered_betas / len(universe) > 0.95
    assert covered_clusters / len(universe) > 0.95


def test_the_cluster_limit_covers_what_the_sector_limit_cannot() -> None:
    """The two concentration limits are complementary, and measurably so.

    Roughly a quarter of the liquid universe has no company sector, and it is
    not a classification failure: those names are funds, and neither SIC nor the
    broker assigns a sector to a fund. AAPU, ACWI, AMDL and AOA are not
    unclassified companies.

    What makes that acceptable is that the correlation clusters catch exactly
    that population. 86.7% of the sector-unclassified names sit in a
    multi-member cluster against 25.3% of the classified ones -- so the limit
    that cannot describe a fund by sector still stops a book holding five
    versions of the same bet.
    """

    import pandas as pd

    from jarvis.risk.clusters import cluster_store
    from jarvis.risk.manager import RiskManager

    snapshots = _universe_snapshots()
    assert snapshots, "no liquid universe snapshot"
    frame = pd.read_parquet(snapshots[-1])
    universe = [
        str(s).strip().upper()
        for s in frame.loc[frame["passed"], "symbol"].dropna()
    ]

    store = cluster_store()

    def clustered(symbols: list[str]) -> float:
        if not symbols:
            return 0.0
        hits = 0
        for symbol in symbols:
            cluster = store.get(symbol)
            if cluster is not None and len(store.members(cluster)) > 1:
                hits += 1
        return hits / len(symbols)

    unknown = [s for s in universe if RiskManager.sector_of(s) == "UNKNOWN"]
    known = [
        s
        for s in universe
        if RiskManager.sector_of(s) not in ("UNKNOWN", "DIVERSIFIED")
    ]

    assert len(unknown) > 100 and len(known) > 100
    # Generous bounds: the property is that coverage is much higher for the
    # names sectors cannot describe, not the exact ratio on one snapshot.
    assert clustered(unknown) > 0.70
    assert clustered(unknown) > 2 * clustered(known)


def test_reference_paths_do_not_depend_on_the_working_directory() -> None:
    """Scheduled tasks start in their log folders. A CWD-relative map path
    found nothing there, and the sector, cluster and beta limits and the
    earnings blackout all silently stopped binding (2026-09-23..25)."""
    from jarvis.providers.broker.earnings import DEFAULT_CALENDAR_PATH
    from jarvis.providers.broker.sectors import DEFAULT_STORE_PATH
    from jarvis.risk.beta import DEFAULT_BETA_PATH
    from jarvis.risk.clusters import DEFAULT_CLUSTER_PATH
    from jarvis.storage.bars import DAILY_BARS

    for path in (DEFAULT_CALENDAR_PATH, DEFAULT_STORE_PATH, DEFAULT_BETA_PATH,
                 DEFAULT_CLUSTER_PATH, DAILY_BARS):
        assert path.is_absolute(), path
