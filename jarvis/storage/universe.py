"""Point-in-time security universe.

A cross-sectional backtest is only as honest as the universe it ranks over. If
the candidate list is "tickers that exist today", every result is inflated by
survivorship: the companies that failed are simply absent, and failure is
exactly the outcome a strategy needed to avoid.

Tiingo publishes a supported-ticker file covering every symbol it carries, live
and dead, with listing and delisting dates. Measured 2026-09-02: 101,286 USD
tickers, of which **41,905 (41.4%) have already ended**. Building a universe
from live names alone therefore discards four securities in ten.

Two limitations of that file are load-bearing, and both are encoded below rather
than left in a comment for someone to rediscover.

**`exchange` is terminal, not point-in-time.** SVB Financial appears as `SIVBQ`
on `PINK` spanning 1990-2026, but it traded on NASDAQ until it failed in March
2023. Filtering a 2015 universe to "NASDAQ and NYSE" would silently exclude it —
and every other company that later collapsed to the pink sheets. Exchange
filtering reintroduces survivorship bias through the back door, so
`listed_on()` refuses to do it for a historical date. Liquidity screening is the
correct substitute, computed point-in-time from actual bars.

**Coverage of pre-2010 failures is absent.** `LEHMQ`, `WAMUQ`, and `ENRNQ` are
not in the file at all. Backtests reaching before roughly 2010 carry irreducible
survivorship bias, so `RESEARCH_START_FLOOR` marks where the data stops
supporting the claim.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

from jarvis.core.clock import utc_now

SUPPORTED_TICKERS_URL = (
    "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
)

# Below this date, delisted coverage is too sparse for a cross-sectional claim.
# Pre-2010 failures (Lehman, WaMu, Enron) are absent from the source entirely.
RESEARCH_START_FLOOR = dt.date(2010, 1, 1)

# Asset types that are safe to filter on: unlike exchange, these do not change
# retroactively. Mutual funds (and the NMFQS pseudo-exchange they sit on) are
# not tradeable at this broker and are excluded.
TRADEABLE_ASSET_TYPES = frozenset({"Stock", "ETF"})

# Non-US venues. Excluding these is NOT the exchange trap described above, and
# the distinction is worth being precise about.
#
# The trap concerns the US venue *downgrade path*: a company listed on NASDAQ
# that fails and falls to PINK. Its row records the terminal venue, so screening
# for major US exchanges silently removes failures. Every US venue is therefore
# kept, PINK and the OTC tiers included.
#
# Foreign markets are not on that path. A US-listed company does not collapse
# onto the Shanghai exchange. These rows are separate securities that Robinhood
# cannot trade at all, and dropping them removes noise rather than survivors.
#
# They must be excluded explicitly because currency does not catch them:
# Shanghai B-shares (SHGB) are quoted in USD.
FOREIGN_EXCHANGES = frozenset(
    {"SHG", "SHE", "SHGB", "LSE", "HK", "HKG", "TSE", "TSX", "ASX", "NMFQS"}
)

SCHEMA_COLUMNS = [
    "ticker",
    "exchange",
    "asset_type",
    "currency",
    "start_date",
    "end_date",
]


class UniverseError(RuntimeError):
    """A universe query that would produce a biased or meaningless result."""


@dataclass(frozen=True)
class UniverseStats:
    total: int
    tradeable: int
    live: int
    dead: int
    as_of: dt.datetime

    @property
    def dead_fraction(self) -> float:
        return self.dead / self.tradeable if self.tradeable else 0.0


class UniverseRepository:
    """Stores and queries the point-in-time listed-security universe."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "supported_tickers.parquet"

    # -- ingest ------------------------------------------------------------

    @staticmethod
    def parse_supported_tickers(payload: bytes) -> pd.DataFrame:
        """Parse the zipped supported-tickers CSV into the storage schema."""
        archive = zipfile.ZipFile(io.BytesIO(payload))
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"))
            records = [
                {
                    "ticker": (row.get("ticker") or "").strip().upper(),
                    "exchange": (row.get("exchange") or "").strip(),
                    "asset_type": (row.get("assetType") or "").strip(),
                    "currency": (row.get("priceCurrency") or "").strip(),
                    "start_date": row.get("startDate") or "",
                    "end_date": row.get("endDate") or "",
                }
                for row in reader
            ]

        frame = pd.DataFrame.from_records(records, columns=SCHEMA_COLUMNS)
        frame = frame[frame["ticker"] != ""]

        for col in ("start_date", "end_date"):
            frame[col] = pd.to_datetime(frame[col], errors="coerce").dt.date

        # A row without dates cannot answer "was this listed on D", which is the
        # only question this table exists to answer.
        frame = frame.dropna(subset=["start_date", "end_date"])
        frame = frame.drop_duplicates(subset=["ticker"], keep="last")
        return frame.sort_values("ticker").reset_index(drop=True)

    def refresh(self, *, timeout: float = 180.0) -> UniverseStats:
        """Download the current supported-ticker file and store it.

        Overwrites deliberately: this file is a snapshot of what the provider
        carries now, not a point-in-time series. The point-in-time information
        lives in the start/end date columns, which is why they are trusted and
        `exchange` is not.
        """
        response = httpx.get(
            SUPPORTED_TICKERS_URL, timeout=timeout, follow_redirects=True
        )
        response.raise_for_status()
        frame = self.parse_supported_tickers(response.content)

        tmp = self.path.with_suffix(".parquet.tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(self.path)
        return self.stats()

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            raise UniverseError(
                f"no universe file at {self.path}. Run `jarvis universe refresh` "
                "before building a point-in-time universe."
            )
        return pd.read_parquet(self.path)

    # -- queries -----------------------------------------------------------

    def tradeable(self, currency: str = "USD") -> pd.DataFrame:
        """Rows that are plausibly tradeable at this broker.

        Filters on properties that do not change retroactively: asset type,
        currency, and whether the listing is on a foreign market. A stock does
        not become a mutual fund, and a US listing does not become a Shanghai
        one, so none of these reintroduce survivorship bias.

        Currency alone is insufficient. Shanghai B-shares are quoted in USD and
        would otherwise sit in a US universe, as would the `:BE`/`:MU`/`:LSE`
        cross-listings.
        """
        frame = self.load()
        frame = frame[frame["currency"] == currency]
        frame = frame[frame["asset_type"].isin(TRADEABLE_ASSET_TYPES)]
        frame = frame[~frame["exchange"].isin(FOREIGN_EXCHANGES)]
        # Foreign cross-listings carry a venue suffix, e.g. "04I:BE".
        frame = frame[~frame["ticker"].str.contains(":", regex=False, na=False)]
        return frame.reset_index(drop=True)

    def listed_on(
        self,
        date: dt.date,
        *,
        currency: str = "USD",
        exchanges: list[str] | None = None,
        allow_exchange_filter: bool = False,
    ) -> list[str]:
        """Tickers listed on `date`, including ones that later died.

        `exchanges` is refused by default. The exchange column records where a
        security trades *now*, so filtering a historical date by it excludes the
        companies that later fell to the pink sheets — which is survivorship
        bias wearing a different hat. Pass `allow_exchange_filter=True` only for
        a present-day screen, where the column means what it says.
        """
        if exchanges and not allow_exchange_filter:
            raise UniverseError(
                "refusing to filter a point-in-time universe by exchange: the "
                "exchange column is the security's CURRENT venue, not its venue "
                f"on {date}. Companies that later moved to PINK (SIVBQ, FRCB) "
                "would be excluded from historical universes, reintroducing "
                "survivorship bias. Screen on point-in-time liquidity instead, "
                "or pass allow_exchange_filter=True for a present-day screen."
            )

        frame = self.tradeable(currency=currency)
        mask = (frame["start_date"] <= date) & (frame["end_date"] >= date)
        frame = frame[mask]
        if exchanges:
            frame = frame[frame["exchange"].isin(exchanges)]
        return sorted(frame["ticker"].tolist())

    def lifespan(self, ticker: str) -> tuple[dt.date, dt.date] | None:
        frame = self.load()
        row = frame[frame["ticker"] == ticker.strip().upper()]
        if row.empty:
            return None
        return (row.iloc[0]["start_date"], row.iloc[0]["end_date"])

    def is_dead(self, ticker: str, as_of: dt.date | None = None) -> bool | None:
        """Whether a ticker had stopped trading by `as_of`. None if unknown."""
        span = self.lifespan(ticker)
        if span is None:
            return None
        return span[1] < (as_of or dt.date.today())

    def delisted_between(self, start: dt.date, end: dt.date) -> list[str]:
        """Tickers that stopped trading in a window.

        Useful for auditing a backtest: any of these held at delisting must have
        been handled explicitly rather than silently vanishing from the panel.
        """
        frame = self.tradeable()
        mask = (frame["end_date"] >= start) & (frame["end_date"] <= end)
        return sorted(frame[mask]["ticker"].tolist())

    def stats(self) -> UniverseStats:
        frame = self.load()
        tradeable = self.tradeable()
        today = dt.date.today()
        dead = int((tradeable["end_date"] < today - dt.timedelta(days=7)).sum())
        return UniverseStats(
            total=len(frame),
            tradeable=len(tradeable),
            live=len(tradeable) - dead,
            dead=dead,
            as_of=utc_now(),
        )

    # -- bias auditing -----------------------------------------------------

    # A universe younger than this cannot be judged on survivorship: not enough
    # time has passed for its members to have died yet.
    AUDITABLE_AGE = dt.timedelta(days=365)

    def survivorship_audit(
        self, tickers: list[str], date: dt.date
    ) -> dict[str, object]:
        """Report what a candidate universe is missing as of `date`.

        Run this against any universe a strategy actually used. A *historical*
        universe containing no securities that subsequently died is not a clean
        universe; it is a survivorship-biased one.

        That inference only holds with hindsight. Screening today legitimately
        yields no dead names, because nothing has had time to die. Warning on
        that would fire on every live screen and teach the operator to ignore
        the one signal this function exists to raise, so recent dates are
        reported as not auditable rather than as suspicious.
        """
        listed = set(self.listed_on(date))
        supplied = {t.strip().upper() for t in tickers}
        today = dt.date.today()

        died_later = []
        for ticker in supplied:
            span = self.lifespan(ticker)
            if span and span[1] < today - dt.timedelta(days=7):
                died_later.append(ticker)

        auditable = (today - date) >= self.AUDITABLE_AGE
        missing = listed - supplied

        if not auditable:
            warning = ""
            clean: bool | None = None
        elif died_later:
            warning = ""
            clean = True
        else:
            warning = (
                f"universe as of {date} contains no securities that later died, "
                "yet enough time has passed for some to have done so; it is "
                "almost certainly survivorship-biased"
            )
            clean = False

        return {
            "as_of": date,
            "supplied": len(supplied),
            "listed_that_day": len(listed),
            "missing_from_supplied": len(missing),
            "supplied_that_later_died": len(died_later),
            "auditable": auditable,
            "survivorship_clean": clean,
            "not_listed_that_day": sorted(supplied - listed)[:20],
            "warning": warning,
        }

    def research_floor_warning(self, start: dt.date) -> str:
        """Warn when a backtest reaches before reliable delisted coverage."""
        if start < RESEARCH_START_FLOOR:
            return (
                f"backtest starts {start}, before {RESEARCH_START_FLOOR}. Pre-2010 "
                "failures (LEHMQ, WAMUQ, ENRNQ) are absent from the ticker "
                "source, so survivorship bias in this period is irreducible and "
                "results should be treated as optimistic by an unknown amount."
            )
        return ""
