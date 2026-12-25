"""Download SEC Insider Transactions Data Sets and keep open-market trades.

    python scripts/pull_form345.py      # resumable

Quarterly zips 2012Q1-2026Q2 from sec.gov; keeps Forms 4/4A non-derivative
rows with transaction code P (open-market purchase) or S (open-market sale),
joined to the filing date (the day the trade became public), issuer, owner and
role. Zips are deleted after parsing. Output:
C:\\Users\\you\\jarvis\\data\\research\\form345\\open_market.parquet
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(r"C:\Users\you\jarvis\data")
OUT = DATA / "research/form345"
BASES = ["https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/",
         "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/"]


def ua() -> str:
    from dotenv import dotenv_values

    return dotenv_values(DATA.parent / ".env")["SEC_USER_AGENT"]


def fetch(quarter: str) -> bytes | None:
    for base in BASES:
        req = urllib.request.Request(f"{base}{quarter}_form345.zip", headers={"User-Agent": ua()})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    time.sleep(0.5)  # well under SEC's 10 requests/second
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError):
                time.sleep(5 * (attempt + 1))
    return None


def read(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    with z.open(name) as fh:
        return pd.read_csv(fh, sep="\t", usecols=lambda c: c in cols, dtype=str,
                           quoting=3, on_bad_lines="skip", encoding="utf-8", encoding_errors="replace")


def parse_zip(raw: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    sub = read(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                                    "ISSUERTRADINGSYMBOL", "AFF10B5ONE"])
    tr = read(z, "NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                       "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD",
                                       "DIRECT_INDIRECT_OWNERSHIP", "EQUITY_SWAP_INVOLVED"])
    own = read(z, "REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP",
                                        "RPTOWNER_TITLE"])
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
    own = own.drop_duplicates("ACCESSION_NUMBER")  # first reporting owner per filing
    df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
    for c in ("FILING_DATE", "TRANS_DATE"):
        df[c] = pd.to_datetime(df[c], format="%d-%b-%Y", errors="coerce")
    for c in ("TRANS_SHARES", "TRANS_PRICEPERSHARE"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for year in range(2012, 2027):
        for q in range(1, 5):
            quarter = f"{year}q{q}"
            part = OUT / f"{quarter}.parquet"
            if not part.exists():
                raw = fetch(quarter)
                if raw is None:
                    print(quarter, "not available", flush=True)
                    continue
                parse_zip(raw).to_parquet(part)
            parts.append(pd.read_parquet(part))
            print(quarter, len(parts[-1]), flush=True)
    allrows = pd.concat(parts, ignore_index=True)
    allrows.to_parquet(OUT / "open_market.parquet")
    print("total rows", len(allrows), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
