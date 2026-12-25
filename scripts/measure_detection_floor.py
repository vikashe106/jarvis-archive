"""Ledger 43's detection floor, with the tracking error measured instead of assumed.

Ledger 43 injected a known edge into 33.6 years of SPY returns at an ASSUMED 6%/yr
tracking error and found a 4%/yr floor at the registry bar. Panel studies differ on
both inputs: they cover 10 years (or 2.4), and their tracking error is whatever the
book actually ran at. This measures that and recomputes the floor. A measurement
of the method's power, not a test of any signal.

The floor uses the normal approximation, (z(1 - a/2) + z(power)) * TE / sqrt(years),
checked first against ledger 43's simulated 4%/yr at its own inputs. Like ledger 43
it assumes a constant edge and independent noise, so it is an optimistic floor.

    python scripts/measure_detection_floor.py --panel swing_panel_10y_v2.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from attribute_swing_trend import _portfolio

from jarvis.paths import data_root
from jarvis.research.hypothesis_registry import HypothesisRegistry
from jarvis.research.swing_book import GapPolicy
from jarvis.storage.bars import total_return_adjust

TRADING_DAYS = 252
POWER = 0.80
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]


def floor(te: float, years: float, alpha: float, power: float = POWER) -> float:
    return (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * te / np.sqrt(years)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", default="swing_panel_10y_v2.parquet")
    ap.add_argument("--feature", default="above_ma_300_frac")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--decile", type=float, default=0.10)
    ap.add_argument("--registry", default=str(Path(data_root()).parent / "hypothesis_registry.jsonl"))
    args = ap.parse_args()

    check = floor(0.06, 33.6, 0.00278)
    print(f"Formula check vs ledger 43 (TE 6%, 33.6y, p<0.00278): {check:.2%}/yr (ledger 43 simulated: 4%)")

    panel_path = Path(args.panel)
    if not panel_path.exists():
        panel_path = data_root() / "panels" / panel_path
    panel = pd.read_parquet(panel_path, columns=["date", "symbol", args.feature])
    book = _portfolio(panel, args.feature, args.horizon, args.decile, policy=GapPolicy(3, 1.0))
    del panel
    net = pd.Series(book.net, index=pd.to_datetime(pd.Index(book.dates)))

    raw = pd.read_parquet(data_root() / "historical/daily/SPY.parquet").sort_values("date")
    spy = total_return_adjust(raw)
    spy.index = pd.to_datetime(raw["date"]).to_numpy()
    spy = spy.pct_change()

    factors = pd.read_parquet(data_root() / "reference/fama_french_daily.parquet")
    factors["date"] = pd.to_datetime(factors["date"])
    factors = factors.set_index("date")

    joined = pd.concat({"book": net, "spy": spy}, axis=1).join(factors, how="inner").dropna()
    years = len(joined) / TRADING_DAYS
    te_spy = float((joined["book"] - joined["spy"]).std(ddof=1) * np.sqrt(TRADING_DAYS))
    x = np.column_stack([np.ones(len(joined)), joined[FACTORS].to_numpy()])
    y = (joined["book"] - joined["RF"]).to_numpy()
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    te_resid = float((y - x @ beta).std(ddof=x.shape[1]) * np.sqrt(TRADING_DAYS))

    bar = HypothesisRegistry(Path(args.registry)).required_evidence()
    alphas = {"p<0.05": 0.05, "ledger 43 bar p<0.00278": 0.00278,
              f"registry now p<{bar.bonferroni_alpha:.5f} ({bar.trials} trials)": bar.bonferroni_alpha}

    print(f"\nBook: {args.feature}, top {args.decile:.0%}, h={args.horizon}, net; "
          f"{joined.index[0].date()}..{joined.index[-1].date()}, {years:.1f} years matched")
    print(f"Tracking error vs SPY:               {te_spy:.2%}/yr")
    print(f"Residual vol after FF5+Mom (alpha):  {te_resid:.2%}/yr")
    rows = {}
    print(f"\n{'bar':<44} {'TE':>8} {'10.2y':>8} {'2.4y':>8} {'33.6y':>8}")
    for name, a in alphas.items():
        for label, te in (("vs SPY", te_spy), ("FF6 resid", te_resid)):
            f = {span: floor(te, span, a) for span in (years, 2.4, 33.6)}
            rows[f"{name} | {label}"] = {f"{k:.1f}y": round(v, 4) for k, v in f.items()}
            print(f"{name:<44} {label:>8} {f[years]:>8.2%} {f[2.4]:>8.2%} {f[33.6]:>8.2%}")

    out = data_root() / "research/bar_integrity" / f"detection_floor_{panel_path.stem}.json"
    out.write_text(json.dumps({
        "panel": panel_path.name, "feature": args.feature, "years_matched": round(years, 2),
        "te_vs_spy": round(te_spy, 4), "te_ff6_residual": round(te_resid, 4),
        "registry_trials": bar.trials, "registry_alpha": bar.bonferroni_alpha,
        "formula_check_vs_ledger43": round(check, 4), "floors_at_80pct_power": rows,
        "note": "Normal approximation, constant edge, independent noise: an optimistic floor.",
    }, indent=1), encoding="utf-8")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
