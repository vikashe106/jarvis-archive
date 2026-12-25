"""
Swing research/proposal journal — accountability without paper trading.

Every proposal (taken or not) is appended to ~/swing_journal.csv so we can
later evaluate whether the Swing Setup Score actually predicts forward returns.
No execution; this is a research log.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

JOURNAL = Path.home() / "swing_journal.csv"

FIELDS = ["timestamp", "ticker", "direction", "verdict", "setup_type",
          "entry_low", "entry_high", "entry_price", "stop", "target1", "target2",
          "swing_score", "market_bias", "sector_bias", "risk_reward",
          "max_dollar_risk", "data_fresh", "catalyst_flags",
          "taken", "outcome"]


def log_proposal(proposal, sector_bias: str = "", catalyst_flags: str = "",
                 taken: str = "", outcome: str = "", fill_price: float | str = "",
                 path: Path = JOURNAL) -> Path:
    """Append a proposal row. `proposal` is a TradeProposal.
    Pass `fill_price` when the trade is taken to record the actual execution price.
    """
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ticker": proposal.ticker, "direction": proposal.direction,
        "verdict": proposal.verdict, "setup_type": proposal.setup_type,
        "entry_low": proposal.entry_zone[0], "entry_high": proposal.entry_zone[1],
        "entry_price": fill_price,
        "stop": proposal.stop, "target1": proposal.target1,
        "target2": proposal.target2, "swing_score": proposal.score,
        "market_bias": proposal.market_bias, "sector_bias": sector_bias,
        "risk_reward": proposal.risk_reward,
        "max_dollar_risk": proposal.max_dollar_risk,
        "data_fresh": proposal.data_fresh, "catalyst_flags": catalyst_flags,
        "taken": taken, "outcome": outcome,
    }
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    return path


def load_journal(path: Path = JOURNAL):
    import pandas as pd
    if not path.exists():
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(path)


def mark_taken(ticker: str, taken: bool, fill_price: float | None = None,
               path: Path = JOURNAL) -> bool:
    """Mark the most recent proposal for `ticker` as taken/not.

    Pass `fill_price` to record the actual execution price in entry_price.
    Returns True if the row was found and updated.
    """
    import pandas as pd
    if not path.exists():
        return False
    df = pd.read_csv(path)
    mask = df["ticker"] == ticker
    if not mask.any():
        return False
    idx = df[mask].index[-1]
    df["taken"] = df["taken"].astype(object)
    df.loc[idx, "taken"] = "yes" if taken else "no"
    if fill_price is not None:
        if "entry_price" not in df.columns:
            df["entry_price"] = ""
        df["entry_price"] = df["entry_price"].astype(object)
        df.loc[idx, "entry_price"] = fill_price
    df.to_csv(path, index=False)
    return True


if __name__ == "__main__":
    print(f"Journal: {JOURNAL}  ({'exists' if JOURNAL.exists() else 'not created yet'})")
