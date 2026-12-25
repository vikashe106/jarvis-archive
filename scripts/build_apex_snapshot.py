"""Build the current fundamental snapshot APEX actually needs.

`build_fundamental_panel.py` computes features at ~128 monthly rebalance dates
because research needs a history to walk forward through. That is the right
shape for a backtest and the wrong shape for a scan: the scan reads one row per
symbol, the latest, and throws the other 127 away. The cost of the difference is
not small -- the panel build is O(dates x companies) and takes hours, and it
grows with every CIK added, so the thing that makes the scan broader also makes
it slower to rebuild.

This computes ONE date. Same `compute_features`, same `UniverseScreen`, same
point-in-time discipline -- a feature still uses only facts filed by the as-of
date -- just not 128 times over.

**It carries the filer's reporting currency, and that is the point of computing
it here.** `reporting_currency(company)` reads the unit the filer tagged on its
core statements, which is the ground truth for ledger 46 -- a CNY numerator over
a USD market cap inflates every market-cap ratio by the exchange rate. The loop
already holds the parsed company, so the column is free; asking for it at scan
time would mean re-reading 2,263 multi-megabyte documents every thirty minutes.

**It does not replace the research panel and must not be used as one.** There is
no forward return here, no benchmark, and no history, so nothing in this file
can be backtested or walked forward. `data/panels/fundamental_panel.parquet`
remains the research artefact. This is a cache of "what is true today" for a
ranking that only ever asks about today.

**Why a separate file rather than a `--dates 1` flag.** The panel carries
`forward` and `bench_forward` columns that a single-date build cannot populate,
and a research panel silently missing its forward returns is a trap -- every
downstream evaluation would run, report zero rows, and look like a data problem
rather than a misuse. Different shape, different file, different name.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

# The repo root on sys.path, because the scheduler runs this as a SUBPROCESS by
# absolute path. Python then puts `scripts/` on the path -- the script's own
# directory -- and not the repo root, so `import jarvis` raises
# ModuleNotFoundError before a single line of this file executes.
#
# That is the THIRD independent reason the apex_snapshot job had never run. The
# dict-return bug aborted the tick before reaching it, the WakeToRun=False sleep
# window meant it was rarely reached at all, and had it been reached it would
# have died here. Every other script the scheduler launches this way already
# does this; only this one did not.
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.research.fundamental_features import FEATURE_NAMES, compute_features
from jarvis.research.fundamental_universe import UniverseScreen, classify
from jarvis.paths import data_root
from jarvis.research.share_basis import split_events_from_frame
from jarvis.research.fundamentals import (
    FundamentalsRepository,
    TickerMap,
    primary_ticker_map,
    reporting_currency,
)
from jarvis.storage.bars import BarRepository

# JARVIS_DATA_ROOT when set (a worktree run), else <repo>/data as before.
DATA = data_root()
SECTORS_PATH = DATA / "reference/sectors.json"


def fund_symbols() -> set[str]:
    """Tickers whose filer is a commodity pool or currency trust.

    Returns an empty set when the reference file is missing, which keeps the
    build working on a fresh clone rather than failing on a classification that
    only removes nine names.
    """
    try:
        payload = json.loads(SECTORS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {
        str(symbol)
        for symbol, entry in payload.items()
        if isinstance(entry, dict) and str(entry.get("sic")) in FUND_SIC_CODES
    }


# REPO is defined above, next to the sys.path insert that needs it.
DEFAULT_OUT = DATA / "panels/apex_snapshot.parquet"
MIN_PRICE = 3.0

# Commodity pools and currency trusts, excluded by what the filer IS.
#
# SIC 6221 is "Commodity Contracts Brokers & Dealers" and on this universe it
# selects exactly nine names -- USO, UNG, BNO, UGA, GSG, SCO, BTCO, FXY, FXF --
# every one a commodity or currency fund, and nothing else. They are not stocks,
# they have no business to score, and SCO carried a 64% "earnings yield" from a
# trust's gains divided by a fund share price.
#
# TWO OTHER DISCRIMINATORS WERE TRIED AND REJECTED, both on false positives:
#
#   Name keywords ("TRUST", "FUND", "ETF") catch American Assets Trust, Acadia
#   Realty Trust, Camden Property Trust, Digital Realty and Empire State Realty
#   -- REITs are operating companies that happen to be named Trust, and they
#   belong in the ranking. SIC separates them cleanly at 6798.
#
#   Concept count looked decisive -- the funds file 50-100 distinct concepts
#   against 500-600 for an operating company -- until ExxonMobil turned up at
#   100. XOM is not a counterexample to the idea so much as proof the idea
#   measures the wrong thing: it reorganised into ExxonMobil Holdings Corp
#   (CIK 2115436) and the new entity has a short filing history. BlackRock did
#   the same. A concept threshold conflates "is a fund" with "registered
#   recently" and would drop mega-caps.
#
# sectors.json covers 100% of this universe, so nothing falls through.
FUND_SIC_CODES = frozenset({"6221"})


CHECKPOINT_EVERY = 250


#: Columns every row carries. Ordered, because the fingerprint below hashes it.
ROW_SCHEMA: tuple[str, ...] = (
    "date", "symbol", "cik", "completeness", "reporting_currency",
    "fx_converted", *FEATURE_NAMES,
)


def _schema_fingerprint() -> str:
    """A short hash of the row schema.

    Part of what makes a checkpoint applicable, and it was NOT before. The key
    was `as_of|cik_count`, which says nothing about the SHAPE of a row, so
    adding a column and resuming produced a file where most rows lacked it.
    Observed directly: after `fx_converted` was added, 124 of 134 non-USD rows
    came back None because they were recovered from a checkpoint written by the
    previous version of this script. Nothing raised -- pandas is perfectly happy
    to hold a column that is present on some rows and absent on others, and the
    resulting panel looks complete.

    Hashing the schema makes a code change that alters the row invalidate the
    checkpoint, which costs one full rebuild and buys a file that means one
    thing.
    """
    import hashlib

    joined = "|".join(ROW_SCHEMA)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:10]


def _checkpoint_meta(as_of: dt.date, total: int) -> str:
    """What makes a checkpoint applicable. A build for a different as-of date,
    a different CIK count, or a different ROW SCHEMA is a different build, and
    resuming into it would mix two runs into one file."""
    return f"{as_of.isoformat()}|{total}|{_schema_fingerprint()}"


def _load_checkpoint(
    path: Path, as_of: dt.date, total: int
) -> tuple[list[dict], set[str]]:
    """Recover a partial build, or start clean if it does not apply.

    The processed set is read from the sidecar rather than derived from the
    recovered rows. Deriving it from `frame["cik"]` only marks the CIKs that
    produced a row, so every CIK skipped as a fund, a screen rejection or a
    missing price was re-evaluated on every resume -- and re-evaluating means
    re-reading a multi-megabyte filing to reach the same skip. With ~400 skips
    in 2,673 and a build that needs many resumes on this machine, that cost
    compounds every time.
    """
    if path is None or not path.exists():
        return [], set()
    marker = path.with_suffix(".meta")
    try:
        if not marker.exists() or marker.read_text(encoding="utf-8").splitlines()[
            0
        ] != _checkpoint_meta(as_of, total):
            return [], set()
        frame = pd.read_parquet(path)
        rows = frame.to_dict("records")
    except (OSError, ValueError, KeyError, IndexError):
        return [], set()

    processed = path.with_suffix(".processed")
    try:
        done = {
            line.strip()
            for line in processed.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    except OSError:
        # No sidecar: fall back to the rows, which is correct but slower.
        done = {str(c) for c in frame["cik"]} if "cik" in frame else set()
    return rows, done


def _save_checkpoint(
    path: Path, rows: list[dict], done: set[str], as_of: dt.date, total: int
) -> None:
    """Write progress atomically, so a kill mid-write cannot corrupt it.

    Three files, written rows-first and marker-last. The marker is what
    `_load_checkpoint` validates, so a kill between the rows and the marker
    leaves a checkpoint that is simply not resumed -- losing the work, which is
    the safe direction. Writing the marker first would invite resuming into a
    truncated rows file.

    The `.processed` sidecar carries every CIK visited, not just the ones that
    produced a row. Without it the resumed set is derived from the rows, so
    every CIK skipped as a fund, a screen rejection or a missing price is
    re-evaluated on each resume -- and re-evaluating means re-reading a
    multi-megabyte filing to arrive at the same skip.
    """
    if path is None:
        return
    staging = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_parquet(staging, index=False)
    staging.replace(path)

    processed = path.with_suffix(".processed")
    processed_tmp = path.with_suffix(".processed.tmp")
    processed_tmp.write_text("\n".join(sorted(done)), encoding="utf-8")
    processed_tmp.replace(processed)

    path.with_suffix(".meta").write_text(_checkpoint_meta(as_of, total), encoding="utf-8")


def build(
    fundamentals: FundamentalsRepository,
    bars: BarRepository,
    tickers: TickerMap,
    as_of: dt.date,
    *,
    verbose: bool = True,
    checkpoint_path: Path | None = None,
) -> pd.DataFrame:
    screen = UniverseScreen()

    # The most-traded ticker per CIK, not the first alphabetically. See
    # `primary_ticker_map`: first-wins priced Deutsche Bank off an illiquid OTC
    # line and scored a JPMorgan ETN with JPMorgan's financials.
    volumes: dict[str, float] = {}
    universe_dir = DATA / "reference/liquid_universe"
    snapshots = sorted(universe_dir.glob("*.parquet")) if universe_dir.exists() else []
    if snapshots:
        screened = pd.read_parquet(snapshots[-1])
        if "dollar_volume" in screened.columns:
            volumes = {
                str(row.symbol): float(row.dollar_volume)
                for row in screened.itertuples()
                if pd.notna(row.dollar_volume)
            }
    by_cik = primary_ticker_map(bars.symbols(), tickers.cik, volumes)

    funds = fund_symbols()
    ciks = list(fundamentals.cached_ciks())

    # Resume a build that was killed part way through.
    #
    # This build has been killed for memory four times on this machine, twice at
    # almost exactly the same point, and each kill discarded fifteen minutes of
    # completed work. The machine sits at 2GB free against 11GB committed, so
    # the kills are environmental and retrying the whole thing is not a strategy.
    #
    # Checkpointing costs one parquet write per 250 companies and means a kill
    # costs the chunk in flight rather than the run. It is the same lesson the
    # scheduler learned: persist progress, because the thing that interrupts you
    # does not care how much you had done.
    rows, done = _load_checkpoint(checkpoint_path, as_of, len(ciks))
    if done:
        print(
            f"  resuming: {len(done):,} companies already done, "
            f"{len(rows):,} rows recovered",
            flush=True,
        )
    skipped = {
        "no_symbol": 0,
        "unparsed": 0,
        "screened_out": 0,
        "no_price": 0,
        "fund": 0,
    }

    # One FX table for the whole build. An empty one means every non-USD filer
    # produces None for its market-cap ratios -- exactly the behaviour before
    # this existed, discarded rather than silently wrong.
    from jarvis.research.fx import load_fx_table

    fx_table = load_fx_table()
    converted = 0
    if len(fx_table):
        print(
            f"  FX: {len(fx_table):,} daily rates, "
            f"{len(fx_table.currencies)} currencies",
            flush=True,
        )
    else:
        print("  FX table EMPTY: non-USD filers stay discarded", flush=True)

    since_save = 0

    for i, cik in enumerate(ciks, 1):
        if cik in done:
            continue

        # Checkpoint on WORK DONE, not on loop position.
        #
        # The first version tested `i % CHECKPOINT_EVERY` after the `done` skip,
        # so on a resumed run the multiples of 250 landed on already-completed
        # CIKs and were skipped with them. The build advanced from 690 kept rows
        # to 733 and saved nothing, which is the failure this whole mechanism
        # exists to prevent -- a checkpoint that only fires when the loop index
        # happens to miss the resumed set is a checkpoint that stops working
        # exactly when it is being relied on.
        if since_save >= CHECKPOINT_EVERY:
            _save_checkpoint(checkpoint_path, rows, done, as_of, len(ciks))
            since_save = 0
        if verbose and i % 200 == 0:
            print(f"  {i:,}/{len(ciks):,}  kept {len(rows):,}", flush=True)

        symbol = by_cik.get(cik)
        if symbol is None:
            skipped["no_symbol"] += 1
            done.add(cik)
            since_save += 1
            continue
        if symbol in funds:
            skipped["fund"] += 1
            done.add(cik)
            since_save += 1
            continue

        company = fundamentals.read(cik)
        if company is None:
            skipped["unparsed"] += 1
            done.add(cik)
            since_save += 1
            continue

        verdict, _ = classify(company, as_of, screen)
        if not screen.admits(verdict):
            skipped["screened_out"] += 1
            done.add(cik)
            since_save += 1
            continue

        try:
            frame = bars.read(symbol, adjustment="split")
        except (OSError, ValueError, KeyError):
            skipped["no_price"] += 1
            done.add(cik)
            since_save += 1
            continue
        if frame is None or frame.empty:
            skipped["no_price"] += 1
            done.add(cik)
            since_save += 1
            continue

        column = "adj_close" if "adj_close" in frame.columns else "close"
        price = float(frame[column].astype("float64").dropna().iloc[-1])
        if price < MIN_PRICE:
            skipped["no_price"] += 1
            done.add(cik)
            since_save += 1
            continue

        # Ledger 46, closed. The filer's own declared unit drives the
        # conversion and each fact converts at its own filing date. A USD filer
        # takes the identity path and is bit-for-bit unchanged.
        currency = reporting_currency(company)
        # The price is the last adjusted close, so its basis is the last bar;
        # a split since the latest filing must reach the share count too.
        features = compute_features(
            company,
            as_of,
            price=price,
            reporting_currency=currency,
            fx=fx_table,
            split_events=split_events_from_frame(frame),
            price_basis=max(as_of, pd.Timestamp(frame["date"].iloc[-1]).date()),
        )
        if currency and currency.lower() != "usd":
            converted += 1
        row = {
            "date": as_of,
            "symbol": symbol,
            "cik": cik,
            "completeness": features.completeness,
            # The unit the filer actually tagged, which is the authoritative
            # answer to the ledger-46 question. Computed here because this loop
            # already holds the parsed company, so it costs nothing; asking for
            # it at scan time would mean re-reading 2,263 multi-megabyte
            # documents every thirty minutes.
            "reporting_currency": currency,
            # Whether the market-cap ratios in THIS row are expressed in USD.
            #
            # Distinct from `reporting_currency`, which says what the filer
            # used. A CNY filer whose facts converted has reporting_currency
            # "cny" and fx_converted True, and its E/P is directly comparable
            # with a US company's. Without this column the scorer can only see
            # the filer's unit and must assume the worst, which is why the
            # currency guard discarded the ratios even after they were correct.
            #
            # False here means the conversion was NOT possible -- a currency
            # with no FRED series -- and the guard must still discard.
            "fx_converted": bool(
                currency is None
                or currency.lower() == "usd"
                or (features.earnings_yield is not None and len(fx_table))
            ),
        }
        row.update({name: getattr(features, name) for name in FEATURE_NAMES})
        rows.append(row)
        done.add(cik)
        since_save += 1

    if verbose:
        print(f"\n  skipped: {skipped}")
    return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=dt.date.today().isoformat())
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    as_of = dt.date.fromisoformat(args.as_of)
    print(f"building APEX snapshot as of {as_of}...", flush=True)

    out = Path(args.out)
    checkpoint = out.with_suffix(".checkpoint.parquet")

    snapshot = build(
        FundamentalsRepository(DATA / "fundamentals"),
        BarRepository(DATA / "historical"),
        TickerMap.load(DATA / "reference/sec_tickers.json"),
        as_of,
        checkpoint_path=checkpoint,
    )
    if snapshot.empty:
        print("no rows built")
        return 1

    print(f"\nrows       {len(snapshot):,}")
    print(f"symbols    {snapshot['symbol'].nunique():,}")
    print(f"complete   mean {snapshot['completeness'].mean():.1%}")
    print("\nFEATURE COVERAGE")
    for name in FEATURE_NAMES:
        print(f"  {name:<28} {snapshot[name].notna().mean():6.1%}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_suffix(out.suffix + ".partial")
    snapshot.to_parquet(staging, index=False)
    staging.replace(out)
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
