"""
Frozen "final-exam" validation harness — the anti-self-deception layer.

The whole project has tested MANY levers. That means a high risk of multiple-
testing / p-hacking: try enough variants and one looks good by luck. This module
makes honest validation structural, not optional:

  1. FREEZE the config (weights/params/universe/data sources/exclusions) and hash
     it into a model_version BEFORE looking at the test window.
  2. Split time into train / validation / FINAL-EXAM (most recent, untouched).
  3. Run with REALISTIC fills (pessimistic gap-through-stop, costs+slippage).
  4. Report a full panel + alpha vs SPY AND QQQ.
  5. Append every run to an append-only RESEARCH LEDGER and write a per-version
     frozen report that is NOT silently overwritten — re-running the same config
     is a no-op; you must change the config (hence the version) to "re-test".

It deliberately makes it HARDER to fool yourself, and prints a multiple-testing
warning every time. No data is fabricated; missing benchmarks are labelled.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio_sim as ps
import swing_backtest as bt
import swing_config as scfg

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if (_HERE.parent / "scripts/import_mac_ledger.py").is_file() else _HERE
LEDGER = _ROOT / "research_ledger.jsonl"
REPORT_DIR = Path.home() / "research"
TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# config freeze
# --------------------------------------------------------------------------- #
def freeze_config(config: dict) -> str:
    """Deterministic short hash of a config dict -> model_version."""
    canon = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _sortino(daily: pd.Series) -> float:
    d = daily.dropna()
    downside = d[d < 0]
    sd = downside.std()
    return float(d.mean() / sd * np.sqrt(TRADING_DAYS)) if sd and sd > 0 else float("nan")


def _bench_cagr(close: pd.Series, index: pd.DatetimeIndex, years: float) -> float | None:
    if close is None:
        return None
    s = close.reindex(index).ffill().dropna()
    if len(s) < 2 or years <= 0:
        return None
    return float((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1)


def metrics_panel(r: ps.SimResult, qqq_close=None) -> dict:
    eq = r.equity_curve
    daily = eq.pct_change().dropna()
    wins = [t for t in r.trades if t["pnl"] > 0]
    losses = [t for t in r.trades if t["pnl"] <= 0]
    gross_w = sum(t["pnl"] for t in wins)
    gross_l = abs(sum(t["pnl"] for t in losses))
    avg_hold = float(np.mean([t["hold"] for t in r.trades])) if r.trades else float("nan")
    qqq_cagr = _bench_cagr(qqq_close, eq.index, r.years)
    return {
        "CAGR": r.cagr, "maxDD": r.max_dd, "Sharpe": r.sharpe,
        "Sortino": _sortino(daily),
        "Calmar": (r.cagr / abs(r.max_dd)) if r.max_dd else float("nan"),
        "win_rate": r.win_rate,
        "expectancy_ret": float(np.mean([t["ret"] for t in r.trades])) if r.trades else float("nan"),
        "profit_factor": (gross_w / gross_l) if gross_l > 0 else float("nan"),
        "n_trades": r.n_trades, "trades_per_yr": r.n_trades / max(r.years, 1e-9),
        "avg_hold_days": avg_hold, "exposure": r.exposure,
        "cash_drag_note": (f"avg {r.exposure:.0%} invested → ~{(1-r.exposure):.0%} "
                           "cash drag vs a fully-invested benchmark"
                           if r.exposure == r.exposure else "exposure n/a"),
        "spy_cagr": r.spy_cagr, "alpha_vs_spy": r.alpha_cagr,
        "qqq_cagr": qqq_cagr,
        "alpha_vs_qqq": (r.cagr - qqq_cagr) if qqq_cagr is not None else None,
    }


def per_trade_buckets(syms, data, spy_close, config) -> dict:
    """By-regime and by-score-bucket alpha on the FINAL-EXAM window, pessimistic."""
    lo, hi = config["test"]
    profile = scfg.SWING_PROFILES[config.get("profile", "balanced_swing")]
    elo, ehi = pd.Timestamp(lo), pd.Timestamp(hi)
    trades = []
    for s in syms:
        df = data.get(s)
        if df is None:
            continue
        sec = data.get(bt.sc.SECTOR_FOR.get(s)) if hasattr(bt, "sc") else None
        trades += bt.backtest_full_score(
            df, spy_close, sector_close=(sec["Close"] if sec is not None else None),
            grace_days=config.get("grace_days", 5),
            trail_atr=config.get("trail_atr"), atr_target=config.get("atr_target", 3.0),
            entry_lo=elo, entry_hi=ehi, profile=profile, pessimistic=True,
            cost=config.get("cost", 0.0020))
    def grp(key):
        out = {}
        for t in trades:
            out.setdefault(t[key], []).append(t["alpha"])
        return {k: (float(np.mean(v)), len(v)) for k, v in out.items()}
    return {"by_regime": grp("regime"), "by_score_bucket": grp("bucket"),
            "n": len(trades)}


# --------------------------------------------------------------------------- #
# report + ledger
# --------------------------------------------------------------------------- #
@dataclass
class FrozenReport:
    model_version: str
    run_at: str
    config: dict
    windows: dict                       # {train: metrics, val: metrics, test: metrics}
    buckets: dict
    benchmarks_note: str
    warnings: list = field(default_factory=list)


def append_ledger(entry: dict) -> None:
    if _ROOT != _HERE:
        import sys

        if str(_ROOT) not in sys.path:
            sys.path.insert(0, str(_ROOT))
        from scripts.import_mac_ledger import normalize

        entry = normalize(json.loads(json.dumps(entry, default=str)))
    LEDGER.parent.mkdir(exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str, allow_nan=False) + "\n")


def _write_frozen(report: FrozenReport) -> tuple[Path, bool]:
    """Write per-version report; do NOT overwrite a different prior run of the
    same version. Returns (path, written?)."""
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / f"final_exam_{report.model_version}.json"
    if path.exists():
        return path, False              # same config already frozen — no silent overwrite
    path.write_text(json.dumps(report.__dict__, indent=2, default=str))
    return path, True


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run_final_exam(config: dict, data: dict | None = None,
                   spy_close=None, qqq_close=None, dry_run: bool = False,
                   write: bool = True) -> FrozenReport:
    """config keys: syms, profile, grace_days, trail_atr, atr_target, cost,
    train/val/test = (lo,hi) ISO date strings, universe_note, data_sources,
    exclusions. Pass data/spy/qqq to avoid network (tests)."""
    version = freeze_config({k: config[k] for k in sorted(config)})
    syms = config["syms"]
    profile = scfg.SWING_PROFILES[config.get("profile", "balanced_swing")]

    if data is None:
        sec_etfs = {bt.sc.SECTOR_FOR[s] for s in syms if s in bt.sc.SECTOR_FOR}
        raw = bt._download(sorted(set(syms) | {"SPY", "QQQ"} | sec_etfs))
        data = {}
        for s in list(syms) + list(sec_etfs):
            df = bt._frame(raw, s)
            if df is not None:
                data[s] = df
        spy_close = bt._frame(raw, "SPY")["Close"]
        qf = bt._frame(raw, "QQQ")
        qqq_close = qf["Close"] if qf is not None else None

    warnings = [
        "MULTIPLE-TESTING: many levers were already tried on overlapping data. "
        "Treat a single good final-exam result as weak evidence, not proof. The "
        "more configs you freeze, the higher the false-discovery rate.",
        "Universe is survivorship-capped (no delisted names) — results are a "
        "ceiling.",
        "Pessimistic fills + costs applied, but fills are still idealized vs a "
        "live book (partial fills, borrow, real slippage not modeled).",
    ]
    if dry_run:
        return FrozenReport(version, datetime.now().isoformat(timespec="seconds"),
                            config, {}, {}, "dry-run (no compute)", warnings)

    tradeable = [s for s in syms if s in data]
    windows = {}
    for name in ("train", "val", "test"):
        lo, hi = config[name]
        r = ps.simulate(data, spy_close, profile=profile, tradeable=tradeable,
                        grace_days=config.get("grace_days", 5),
                        trail_atr=config.get("trail_atr"),
                        atr_target=config.get("atr_target", 3.0),
                        cost=config.get("cost", 0.0020), pessimistic=True,
                        entry_lo=pd.Timestamp(lo), entry_hi=pd.Timestamp(hi))
        windows[name] = metrics_panel(r, qqq_close)

    buckets = per_trade_buckets(tradeable, data, spy_close, config)
    report = FrozenReport(version, datetime.now().isoformat(timespec="seconds"),
                          config, windows, buckets,
                          "Account alpha vs SPY & QQQ; per-name sector benchmark "
                          "available in swing_backtest (not aggregated here).",
                          warnings)
    if not write:
        return report
    path, written = _write_frozen(report)
    append_ledger({
        "ts": report.run_at, "model_version": version,
        "signal": config.get("signal_name", "swing_system"),
        "train": config["train"], "val": config["val"], "test": config["test"],
        "params": {k: config.get(k) for k in ("grace_days", "trail_atr",
                                              "atr_target", "cost", "profile")},
        "test_alpha_vs_spy": windows["test"]["alpha_vs_spy"],
        "test_sharpe": windows["test"]["Sharpe"],
        "adopted": None, "reason": "logged by final_exam; set adopted manually",
        "report": path.name, "report_written": written})
    return report


def format_report(r: FrozenReport) -> str:
    L = [f"  FINAL EXAM — model_version {r.model_version}  ({r.run_at})",
         f"  config: {r.config.get('signal_name', 'swing_system')} | "
         f"profile {r.config.get('profile', 'balanced_swing')} | "
         f"grace {r.config.get('grace_days')} trail {r.config.get('trail_atr')} "
         f"cost {r.config.get('cost', 0.002)*1e4:.0f}bp"]
    if not r.windows:
        L.append("  (dry-run — config frozen, no compute)")
    for w in ("train", "val", "test"):
        if w in r.windows:
            m = r.windows[w]
            tag = "  ★ FINAL EXAM" if w == "test" else ""
            aqqq = f"{m['alpha_vs_qqq']:+.1%}" if m['alpha_vs_qqq'] is not None else "n/a"
            L.append(f"  [{w}{tag}] {r.config[w][0]}→{r.config[w][1]}  "
                     f"CAGR {m['CAGR']:+.1%} | Sharpe {m['Sharpe']:.2f} | "
                     f"Sortino {m['Sortino']:.2f} | maxDD {m['maxDD']:.1%} | "
                     f"PF {m['profit_factor']:.2f} | {m['n_trades']}tr")
            exp = f"{m['exposure']:.0%}" if m['exposure'] == m['exposure'] else "n/a"
            L.append(f"        αSPY {m['alpha_vs_spy']:+.1%} | αQQQ {aqqq} | "
                     f"win {m['win_rate']:.0%} | hold {m['avg_hold_days']:.0f}d | "
                     f"exposure {exp} (rest = cash drag)")
    if r.buckets:
        br = ", ".join(f"{k}:{v[0]:+.2%}(n{v[1]})" for k, v in r.buckets.get("by_regime", {}).items())
        bs = ", ".join(f"{k}:{v[0]:+.2%}(n{v[1]})" for k, v in r.buckets.get("by_score_bucket", {}).items())
        L.append(f"  test by-regime alpha: {br}")
        L.append(f"  test by-score alpha:  {bs}")
    for w in r.warnings:
        L.append(f"  ⚠ {w}")
    return "\n".join(L)


def _default_config() -> dict:
    return {"signal_name": "grace5_trail2_pessimistic",
            "syms": bt.NEUTRAL_UNIVERSE, "profile": "balanced_swing",
            "grace_days": 5, "trail_atr": 2.0, "atr_target": 20.0, "cost": 0.0020,
            "train": ("2018-06-15", "2021-06-15"),
            "val": ("2021-06-15", "2023-12-15"),
            "test": ("2023-12-15", "2026-06-12"),
            "universe_note": "NEUTRAL_UNIVERSE (survivorship-capped)",
            "data_sources": ["yfinance"], "exclusions": ["no delisted names"]}


def main() -> int:
    import sys
    dry = "--dry-run" in sys.argv
    cfg = _default_config()
    print(format_report(run_final_exam(cfg, dry_run=dry)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
