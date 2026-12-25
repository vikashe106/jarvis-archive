"""Jensen-Kelly-Pedersen global factor data: a wider benchmark for alpha.

`research/factor_model.py` asks whether a return survives the Fama-French five
factors plus momentum. JKP ("Is There a Replication Crisis in Finance?",
Journal of Finance 2023) publish 153 factors grouped into 13 themes --
accruals, debt issuance, investment, low leverage, low risk, momentum, profit
growth, profitability, quality, seasonality, size, short-term reversal, value
-- as daily long-short returns. A strategy whose "alpha" is really one of those
themes now has to survive them.

Data: US, all themes, daily, capped value weights, from data.jkpfactors.com.
Licensed CC BY-NC 4.0 (non-commercial use with attribution): this is a
personal research system; cite "Jensen, Kelly and Pedersen (2023),
jkpfactors.com" wherever these factors are used.

The file is long (one row per theme per date); `parse` pivots it to one column
per theme, named `JKP_<theme>`. Network only in `refresh`.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

__all__ = ["THEMES_URL", "load", "parse", "refresh"]

THEMES_URL = ("https://data.jkpfactors.com/public/"
              "%5Busa%5D_%5Ball_themes%5D_%5Bdaily%5D_%5Bvw_cap%5D.zip")
PARQUET = "jkp_themes_daily.parquet"
META = "jkp_themes_daily.json"
CITATION = "Jensen, Kelly and Pedersen (2023), jkpfactors.com, CC BY-NC 4.0"


def parse(zip_bytes: bytes):
    """Wide daily frame: date index, one `JKP_<theme>` column per theme, decimal returns."""
    import pandas as pd

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        long = pd.read_csv(z.open(name), usecols=["name", "date", "ret"])
    wide = long.pivot_table(index="date", columns="name", values="ret", aggfunc="first")
    wide.index = pd.to_datetime(wide.index).date
    wide.columns = [f"JKP_{c}" for c in wide.columns]
    return wide.sort_index()


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "JARVIS research (personal, non-commercial)"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def refresh(reference_dir: Path, *, fetch=_get) -> dict[str, Any]:
    frame = parse(fetch(THEMES_URL))
    reference_dir.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    out.index.name = "date"
    out.reset_index().to_parquet(reference_dir / PARQUET, index=False)
    meta = {"fetched": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "url": THEMES_URL,
            "citation": CITATION, "themes": list(frame.columns),
            "first": str(frame.index[0]), "last": str(frame.index[-1]), "rows": len(frame)}
    (reference_dir / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load(reference_dir: Path):
    """The cached wide frame (date index), or None when it has not been fetched."""
    import pandas as pd

    path = reference_dir / PARQUET
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame.set_index("date")
