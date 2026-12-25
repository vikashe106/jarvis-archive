"""
Weekly companion script for the summer 2026 investing project.

Workflow each Friday (orchestrated by Claude, since Robinhood MCP only works
inside an authenticated Claude session):

  1. Claude calls Robinhood MCP -> writes live positions to a state JSON.
  2. Claude runs `python3 weekly_update.py --cash <new_deposit>`.
  3. This script: re-runs Markowitz on the Robinhood target universe,
     compares current vs Signal Hunter targets vs optimizer output,
     computes the 7 KPIs, appends a row to the KPI Log tab in the budget
     xlsx, recommends buys for this week's cash, prints a clean report.

CLI:
  --state   Path to positions JSON (default: ~/.weekly_state.json)
  --xlsx    Path to summer_budget.xlsx (default: ~/Downloads/summer_budget.xlsx)
  --cash    New cash to deploy this week in USD (default: 0)
  --no-mkv  Skip the Markowitz rerun (default: rerun every week)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# --------------------------------------------------------------------------- #
# Static configuration -- Signal Hunter target weights
# --------------------------------------------------------------------------- #

# Robinhood sub-portfolio (12-24 mo horizon). Targets comply with 25% per-asset
# cap from the user's stated constraints.
ROBINHOOD_TARGETS = {
    "QQQ":  0.25,   # mega-cap growth / momentum
    "VTV":  0.25,   # large-cap value rotation
    "VBR":  0.20,   # small-cap value
    "XLE":  0.15,   # cyclical / value energy
    "SGOV": 0.15,   # short-Treasury ballast
}

# Intentional satellite / thesis positions. These are held on purpose and are
# NOT drift to unwind toward the targets above -- the report labels them
# "thesis" and suppresses the misleading drift-vs-target flag. Everything held
# but not in ROBINHOOD_TARGETS or here is treated as "legacy" (pre-strategy
# leftovers to reallocate as cash arrives).
THESIS_HOLDS = {
    "XYZ",    # example
}

# Roth IRA sub-portfolio (30+ yr horizon). Tracked for reporting only --
# allocations are handled separately .
ROTH_TARGETS = {
    "VTI":  0.35,
    "VXUS": 0.15,
    "SCHD": 0.15,
    "VGT":  0.10,
    "VHT":  0.10,
    "SGOV": 0.15,
}

# Sector mapping for the Top-Sector-% KPI
SECTOR_MAP = {
    "QQQ": "Tech",   "VGT": "Tech",   "VTV": "Value",  "VBR": "Small-Value",
    "XLE": "Energy", "VHT": "Health", "SGOV": "Cash",  "VTI": "US Broad",
    "VXUS": "Intl",  "SCHD": "Div",   "NVDA": "Tech",  "PLTR": "Tech",
    "TSLA": "Auto",
}

RISK_FREE_RATE = 0.04
TRADING_DAYS = 252
MAX_WEIGHT = 0.25
MIN_WEIGHT = 0.00
LOOKBACK_YEARS = 5
REBAL_ABS_BAND = 0.05
REBAL_REL_BAND = 0.25

# Defer to the single source of truth when available; the literals above remain
# as a standalone fallback so this script never hard-breaks if the config
# module is moved or missing.
try:
    import investing_config as _cfg
    ROBINHOOD_TARGETS = dict(_cfg.TAXABLE.targets)
    ROTH_TARGETS = dict(_cfg.ROTH.targets)
    THESIS_HOLDS = set(_cfg.THESIS_HOLDS)
    SECTOR_MAP = {**SECTOR_MAP, **_cfg.SECTOR_MAP}
    MAX_WEIGHT = _cfg.MAX_WEIGHT
    REBAL_ABS_BAND, REBAL_REL_BAND = _cfg.REBAL_ABS_BAND, _cfg.REBAL_REL_BAND
except Exception as _e:
    print(f"  [config] using built-in fallback targets ({_e})")

# --------------------------------------------------------------------------- #
# State + data loading
# --------------------------------------------------------------------------- #

@dataclass
class State:
    as_of: datetime
    cash: float
    positions: pd.DataFrame  # symbol, shares, price, market_value

    @property
    def equity(self) -> float:
        return float(self.positions["market_value"].sum())

    @property
    def total(self) -> float:
        return self.equity + self.cash


def load_state(path: Path) -> State:
    """Read the positions JSON written by Claude from live MCP data."""
    if not path.exists():
        raise FileNotFoundError(
            f"State file {path} not found. Have Claude write it from "
            f"get_positions output before running this script."
        )
    with path.open() as f:
        data = json.load(f)
    pos = pd.DataFrame(data["positions"],
                       columns=["symbol", "shares", "price", "market_value"])
    pos["market_value"] = pos["market_value"].fillna(pos["shares"] * pos["price"])
    return State(
        as_of=datetime.fromisoformat(data["as_of"]),
        cash=float(data.get("cash", 0.0)),
        positions=pos,
    )


def download_prices(tickers: list[str], lookback_years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    end = datetime.today()
    start = end - timedelta(days=lookback_years * 365)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=False, group_by="ticker")
    if isinstance(raw.columns, pd.MultiIndex):
        prices = pd.DataFrame({t: raw[t]["Close"] for t in tickers
                               if t in raw.columns.levels[0]})
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return prices.dropna()


# --------------------------------------------------------------------------- #
# Markowitz on the Robinhood target universe
# --------------------------------------------------------------------------- #

def _bounds(n: int) -> list[tuple[float, float]]:
    return [(MIN_WEIGHT, MAX_WEIGHT)] * n


def optimize_max_sharpe(annual_ret: pd.Series, annual_cov: pd.DataFrame,
                        rf: float) -> tuple[np.ndarray, dict]:
    n = len(annual_ret)

    def neg_sharpe(w):
        r = float(w @ annual_ret.values)
        s = float(np.sqrt(w @ annual_cov.values @ w))
        return -(r - rf) / s if s > 0 else 1e6

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    res = minimize(neg_sharpe, np.full(n, 1.0 / n), method="SLSQP",
                   bounds=_bounds(n), constraints=cons,
                   options={"ftol": 1e-10, "maxiter": 500})
    w = res.x
    r = float(w @ annual_ret.values)
    vol = float(np.sqrt(w @ annual_cov.values @ w))
    return w, {"return": r, "volatility": vol, "sharpe": (r - rf) / vol,
               "success": res.success}


def generate_frontier(annual_ret, annual_cov, rf, n_points=40):
    n = len(annual_ret)
    # GMV
    res_gmv = minimize(lambda w: float(w @ annual_cov.values @ w),
                       np.full(n, 1.0 / n), method="SLSQP", bounds=_bounds(n),
                       constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},))
    r_min = float(res_gmv.x @ annual_ret.values)
    # Max return feasible
    res_max = minimize(lambda w: -float(w @ annual_ret.values),
                       np.full(n, 1.0 / n), method="SLSQP", bounds=_bounds(n),
                       constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},))
    r_max = -res_max.fun

    rows = []
    for t in np.linspace(r_min, r_max, n_points):
        cons = (
            {"type": "eq", "fun": lambda w: w.sum() - 1.0},
            {"type": "eq", "fun": lambda w, t=t: float(w @ annual_ret.values) - t},
        )
        r = minimize(lambda w: float(w @ annual_cov.values @ w),
                     np.full(n, 1.0 / n), method="SLSQP",
                     bounds=_bounds(n), constraints=cons,
                     options={"ftol": 1e-10, "maxiter": 500})
        if r.success:
            vol = float(np.sqrt(r.x @ annual_cov.values @ r.x))
            rows.append({"return": t, "volatility": vol})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Allocation comparison + buy recommendation
# --------------------------------------------------------------------------- #

def compare_allocation(state: State,
                       targets: dict[str, float],
                       optimizer_w: dict[str, float]) -> pd.DataFrame:
    """Build a 3-way comparison: current vs Signal Hunter target vs optimizer."""
    held = state.positions.set_index("symbol")["market_value"].to_dict()
    total = state.equity if state.equity > 0 else 1.0

    all_syms = sorted(set(held) | set(targets) | set(optimizer_w))
    rows = []
    for s in all_syms:
        cur_val = held.get(s, 0.0)
        cur_w = cur_val / total
        tgt_w = targets.get(s, 0.0)
        opt_w = optimizer_w.get(s, 0.0)
        if s in targets:
            category = "target"
        elif s in THESIS_HOLDS:
            category = "thesis"
        else:
            category = "legacy"
        # Drift only means something for target names; for thesis/legacy the
        # target weight is 0, so a "+42%" drift would falsely read as "unwind".
        drift = cur_w - tgt_w if category == "target" else np.nan
        # 5/25 rebalancing rule (Larimore/Swedroe): act only when drift
        # exceeds 5pp absolute OR 25% relative to the target weight. The
        # relative leg matters for small sleeves (a 15% sleeve at 11.25% is
        # off by only 3.75pp but 25% relative — that's real drift).
        if category == "target" and tgt_w > 0:
            band_hit = (abs(drift) >= REBAL_ABS_BAND
                        or abs(drift) / tgt_w >= REBAL_REL_BAND)
            band = "REBALANCE" if band_hit else "in band"
        else:
            band = "—"
        rows.append({
            "band": band,
            "ticker": s,
            "current_value": cur_val,
            "current_weight": cur_w,
            "target_weight": tgt_w,
            "optimizer_weight": opt_w,
            "drift_vs_target": drift,
            "category": category,
            "in_target_universe": s in targets,
        })
    # Sort order: targets (by weight) first, then thesis, then legacy.
    _rank = {"target": 0, "thesis": 1, "legacy": 2}
    df = pd.DataFrame(rows)
    df["_rank"] = df["category"].map(_rank)
    return df.sort_values(
        ["_rank", "target_weight", "current_value"],
        ascending=[True, False, False]
    ).drop(columns="_rank").reset_index(drop=True)


def recommend_buys(state: State, targets: dict[str, float],
                   new_cash: float, cash_is_new: bool = True) -> pd.DataFrame:
    """Allocate cash toward whatever target positions are most underweight.

    cash_is_new=True  -> `new_cash` is a fresh deposit not yet in state.cash
                         (the normal weekly-deposit path).
    cash_is_new=False -> `new_cash` is already sitting in state.cash (e.g.
                         sale proceeds being redeployed); adding it again
                         would double-count it in the target math.
    """
    if new_cash <= 0:
        return pd.DataFrame(columns=["ticker", "buy_value", "buy_pct_of_cash"])

    future_total = state.total + (new_cash if cash_is_new else 0.0)
    held = state.positions.set_index("symbol")["market_value"].to_dict()

    gaps = {}
    for sym, tgt_w in targets.items():
        target_value = tgt_w * future_total
        current_value = held.get(sym, 0.0)
        gap = target_value - current_value
        if gap > 0:
            gaps[sym] = gap

    if not gaps:
        return pd.DataFrame([{"ticker": "—", "buy_value": 0.0,
                              "buy_pct_of_cash": 0.0,
                              "note": "Already at or above target"}])

    total_gap = sum(gaps.values())
    rows = []
    if total_gap <= new_cash:
        # Cash is enough to close all gaps; deploy proportionally to gaps but
        # cap at the gap itself (leftover stays as cash).
        for sym, gap in gaps.items():
            rows.append({"ticker": sym, "buy_value": gap,
                         "buy_pct_of_cash": gap / new_cash})
    else:
        # Cash is short; scale proportionally to gap size.
        scale = new_cash / total_gap
        for sym, gap in gaps.items():
            rows.append({"ticker": sym, "buy_value": gap * scale,
                         "buy_pct_of_cash": (gap * scale) / new_cash})

    return pd.DataFrame(rows).sort_values("buy_value", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# KPI computation
# --------------------------------------------------------------------------- #

def compute_kpis(state: State,
                 prices: pd.DataFrame,
                 prev_kpis: pd.DataFrame | None) -> dict:
    """Compute the 7 weekly KPIs."""
    held = state.positions.set_index("symbol")["market_value"]
    total = state.total
    equity = state.equity

    # KPI 1 — total portfolio value (cash + equity)
    portfolio_value = total

    # KPI 2 — weekly return
    if prev_kpis is not None and len(prev_kpis) > 0:
        last_val = float(prev_kpis["portfolio_value"].iloc[-1])
        weekly_return = (portfolio_value - last_val) / last_val if last_val > 0 else np.nan
    else:
        weekly_return = np.nan

    # KPI 3 — rolling 90d Sharpe on the implied portfolio (using current weights
    # against historical prices of held tickers that overlap with our data set)
    overlap = [s for s in held.index if s in prices.columns]
    if overlap and equity > 0:
        w = np.array([held[s] / equity for s in overlap])
        daily_rets = prices[overlap].pct_change().dropna()
        port_rets = daily_rets @ w
        recent = port_rets.tail(90)
        if len(recent) >= 60 and recent.std() > 0:
            ann_ret = float(recent.mean() * TRADING_DAYS)
            ann_vol = float(recent.std() * np.sqrt(TRADING_DAYS))
            rolling_sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol
        else:
            rolling_sharpe = np.nan
    else:
        rolling_sharpe = np.nan

    # KPI 4 — max drawdown from running peak (from KPI Log history)
    if prev_kpis is not None and len(prev_kpis) > 0:
        all_values = list(prev_kpis["portfolio_value"]) + [portfolio_value]
        peak = max(all_values)
        max_dd = (portfolio_value - peak) / peak if peak > 0 else np.nan
    else:
        max_dd = 0.0

    # KPI 5 — top sector % of equity
    if equity > 0:
        sector_pct = {}
        for sym, val in held.items():
            sec = SECTOR_MAP.get(sym, "Other")
            sector_pct[sec] = sector_pct.get(sec, 0) + val / equity
        top_sector = max(sector_pct.items(), key=lambda kv: kv[1])
        top_sector_name, top_sector_pct = top_sector
    else:
        top_sector_name, top_sector_pct = "—", 0.0

    # KPI 6 — portfolio beta to SPY (rolling 90d)
    if overlap and equity > 0:
        spy_prices = download_prices(["SPY"], lookback_years=1)
        if "SPY" in spy_prices.columns:
            spy_rets = spy_prices["SPY"].pct_change().dropna()
            port_rets_aligned, spy_aligned = port_rets.align(spy_rets, join="inner")
            if len(port_rets_aligned) >= 60:
                cov = np.cov(port_rets_aligned, spy_aligned)[0, 1]
                var = np.var(spy_aligned)
                beta = cov / var if var > 0 else np.nan
            else:
                beta = np.nan
        else:
            beta = np.nan
    else:
        beta = np.nan

    # KPI 7 — cash %
    cash_pct = state.cash / total if total > 0 else np.nan

    return {
        "date": state.as_of.date().isoformat(),
        "portfolio_value": portfolio_value,
        "weekly_return": weekly_return,
        "rolling_sharpe_90d": rolling_sharpe,
        "max_drawdown": max_dd,
        "top_sector": top_sector_name,
        "top_sector_pct": top_sector_pct,
        "portfolio_beta": beta,
        "cash_pct": cash_pct,
    }


# --------------------------------------------------------------------------- #
# xlsx writeback
# --------------------------------------------------------------------------- #

KPI_SHEET = "KPI Log"
KPI_HEADERS = [
    "Date", "Portfolio Value", "Weekly Return", "Rolling 90d Sharpe",
    "Max Drawdown", "Top Sector", "Top Sector %", "Beta vs SPY", "Cash %",
]


def read_prev_kpis(xlsx_path: Path) -> pd.DataFrame | None:
    if not xlsx_path.exists():
        return None
    try:
        df = pd.read_excel(xlsx_path, sheet_name=KPI_SHEET, header=0)
        if df.empty or "Portfolio Value" not in df.columns:
            return None
        df = df.rename(columns={
            "Portfolio Value": "portfolio_value",
            "Weekly Return": "weekly_return",
            "Rolling 90d Sharpe": "rolling_sharpe_90d",
            "Max Drawdown": "max_drawdown",
        })
        return df.dropna(subset=["portfolio_value"])
    except (ValueError, KeyError):
        return None


def append_kpi_row(xlsx_path: Path, kpi: dict) -> None:
    """Append a KPI row to the KPI Log tab, creating the tab if needed.
    Preserves formatting on existing sheets."""
    wb = load_workbook(xlsx_path)
    if KPI_SHEET not in wb.sheetnames:
        ws = wb.create_sheet(KPI_SHEET)
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill("solid", fgColor="2B6CB0")
        for col, h in enumerate(KPI_HEADERS, start=1):
            c = ws.cell(row=1, column=col, value=h)
            c.font = header_font
            c.fill = header_fill
            c.alignment = Alignment(horizontal="center")
        ws.column_dimensions["A"].width = 12
        for col_letter in ["B", "C", "D", "E", "F", "G", "H", "I"]:
            ws.column_dimensions[col_letter].width = 18
        next_row = 2
    else:
        ws = wb[KPI_SHEET]
        next_row = ws.max_row + 1
        # Idempotent same-day runs: if the last row's date matches today,
        # overwrite it instead of appending a duplicate.
        if ws.max_row >= 2:
            last_date = ws.cell(row=ws.max_row, column=1).value
            last_date_str = (last_date.isoformat()
                             if hasattr(last_date, "isoformat")
                             else str(last_date))
            if last_date_str == kpi["date"]:
                next_row = ws.max_row

    row_vals = [
        kpi["date"],
        round(kpi["portfolio_value"], 2),
        kpi["weekly_return"] if not pd.isna(kpi["weekly_return"]) else None,
        kpi["rolling_sharpe_90d"] if not pd.isna(kpi["rolling_sharpe_90d"]) else None,
        kpi["max_drawdown"] if not pd.isna(kpi["max_drawdown"]) else None,
        kpi["top_sector"],
        kpi["top_sector_pct"] if not pd.isna(kpi["top_sector_pct"]) else None,
        kpi["portfolio_beta"] if not pd.isna(kpi["portfolio_beta"]) else None,
        kpi["cash_pct"] if not pd.isna(kpi["cash_pct"]) else None,
    ]
    for col, val in enumerate(row_vals, start=1):
        # openpyxl's ws.cell(..., value=None) is a no-op (doesn't clear
        # an existing value), so set .value explicitly to handle NaN→None.
        c = ws.cell(row=next_row, column=col)
        c.value = val
        if col in (3, 5, 7, 9) and val is not None:
            c.number_format = "0.00%"
        elif col == 2 and val is not None:
            c.number_format = "$#,##0.00"
        elif col == 4 and val is not None:
            c.number_format = "0.000"
        elif col == 8 and val is not None:
            c.number_format = "0.00"

    wb.save(xlsx_path)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #

def plot_weekly_frontier(frontier: pd.DataFrame,
                         current_pt: dict | None,
                         opt_pt: dict,
                         outfile: Path) -> None:
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(frontier["volatility"], frontier["return"],
            color="#2b6cb0", lw=2, label="Efficient frontier (target universe)")
    ax.scatter(opt_pt["volatility"], opt_pt["return"], marker="*", s=220,
               color="#d69e2e", edgecolors="black", zorder=5,
               label=f"Max Sharpe (this week)")
    if current_pt and not np.isnan(current_pt.get("volatility", np.nan)):
        ax.scatter(current_pt["volatility"], current_pt["return"], marker="o",
                   s=140, color="#e53e3e", edgecolors="black", zorder=5,
                   label="Current Robinhood")
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Expected annual return")
    ax.set_title(f"Weekly Efficient Frontier — Robinhood target universe — "
                 f"{datetime.today().date()}")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(outfile, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def _pct(x, sig=2):
    if pd.isna(x):
        return "    n/a"
    return f"{x*100:+.{sig}f}%"


def print_report(state: State,
                 alloc: pd.DataFrame,
                 buys: pd.DataFrame,
                 kpi: dict,
                 opt_metrics: dict,
                 new_cash: float) -> None:
    print("\n" + "=" * 78)
    print(f"  WEEKLY UPDATE  —  {state.as_of.date()}")
    print("=" * 78)
    print(f"  Portfolio value: ${state.total:,.2f}  "
          f"(equity ${state.equity:,.2f} + cash ${state.cash:,.2f})")
    if new_cash > 0:
        print(f"  New cash to deploy this week: ${new_cash:,.2f}")

    # --- Allocation comparison ---
    print("\n[1] CURRENT vs SIGNAL HUNTER TARGET vs OPTIMIZER (this week)")
    print("-" * 78)
    t = alloc.copy()
    t["current_value"]    = t["current_value"].map(lambda v: f"${v:>7.2f}")
    t["current_weight"]   = t["current_weight"].map(lambda v: f"{v*100:>6.1f}%")
    t["target_weight"]    = t["target_weight"].map(lambda v: f"{v*100:>6.1f}%")
    t["optimizer_weight"] = t["optimizer_weight"].map(lambda v: f"{v*100:>6.1f}%")
    t["drift_vs_target"]  = t["drift_vs_target"].map(
        lambda v: "     —" if pd.isna(v) else f"{v*100:+6.1f}%")
    t["status"] = t["category"]
    print(t[["ticker", "status", "current_value", "current_weight",
            "target_weight", "optimizer_weight", "drift_vs_target", "band"]]
          .to_string(index=False))
    n_rebal = (alloc["band"] == "REBALANCE").sum()
    if n_rebal:
        print(f"  -> {n_rebal} position(s) outside the 5/25 band. Prefer fixing")
        print(f"     drift with new-cash buys (no tax events) before selling.")

    # --- Buy recommendation ---
    print("\n[2] BUY RECOMMENDATION FOR THIS WEEK")
    print("-" * 78)
    if new_cash <= 0:
        print("  No new cash specified for deployment.")
    elif buys.empty or buys["buy_value"].sum() == 0:
        print("  All target positions are at or above target. Hold cash.")
    else:
        b = buys.copy()
        b["buy_value"]        = b["buy_value"].map(lambda v: f"${v:>7.2f}")
        b["buy_pct_of_cash"]  = b["buy_pct_of_cash"].map(lambda v: f"{v*100:>5.1f}%")
        print(b.to_string(index=False))
        spent = buys["buy_value"].sum()
        leftover = new_cash - spent
        if leftover > 0.5:
            print(f"  Hold ${leftover:.2f} as cash (SGOV).")

    # --- KPI snapshot ---
    sharpe = kpi["rolling_sharpe_90d"]
    beta = kpi["portfolio_beta"]
    cash_pct = kpi["cash_pct"]
    sharpe_s = f"{sharpe:.3f}" if not pd.isna(sharpe) else "n/a"
    beta_s = f"{beta:.2f}" if not pd.isna(beta) else "n/a"
    cash_s = f"{cash_pct*100:.1f}%" if not pd.isna(cash_pct) else "n/a"

    print("\n[3] KPI SNAPSHOT")
    print("-" * 78)
    print(f"  Portfolio value      : ${kpi['portfolio_value']:,.2f}")
    print(f"  Weekly return        : {_pct(kpi['weekly_return'])}")
    print(f"  Rolling 90d Sharpe   : {sharpe_s}")
    print(f"  Max drawdown         : {_pct(kpi['max_drawdown'])}")
    print(f"  Top sector           : {kpi['top_sector']} ({kpi['top_sector_pct']*100:.1f}%)")
    print(f"  Portfolio beta vs SPY: {beta_s}")
    print(f"  Cash %               : {cash_s}")

    # --- Optimizer snapshot ---
    print("\n[4] MARKOWITZ OPTIMIZER — this week's max-Sharpe portfolio")
    print("-" * 78)
    print(f"  Expected return: {opt_metrics['return']:.2%}")
    print(f"  Volatility     : {opt_metrics['volatility']:.2%}")
    print(f"  Sharpe         : {opt_metrics['sharpe']:.3f}")
    print(f"  Note: Optimizer weights can churn week-to-week from estimation")
    print(f"        noise. Use Signal Hunter targets as your anchor; only act")
    print(f"        on drift > 5pp from target.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    global RISK_FREE_RATE
    try:
        from markowitz_optimizer import fetch_live_risk_free
        RISK_FREE_RATE = fetch_live_risk_free(RISK_FREE_RATE)
        print(f"  [rf] live 13-wk T-bill: {RISK_FREE_RATE:.2%}")
    except ImportError:
        pass

    p = argparse.ArgumentParser()
    p.add_argument("--state", default=str(Path.home() / ".weekly_state.json"))
    p.add_argument("--xlsx", default=str(Path.home() / "Downloads" / "summer_budget.xlsx"))
    p.add_argument("--cash", type=float, default=0.0,
                   help="New cash to deploy this week (USD)")
    p.add_argument("--no-mkv", action="store_true",
                   help="Skip the weekly Markowitz rerun")
    p.add_argument("--from-balance", action="store_true",
                   help="--cash refers to settled cash already in the account "
                        "(redeploying sale proceeds), not a new deposit")
    args = p.parse_args()

    state_path = Path(args.state)
    xlsx_path = Path(args.xlsx)

    state = load_state(state_path)

    universe = list(ROBINHOOD_TARGETS.keys())
    prices = download_prices(universe)
    # Guard rows as well as columns: a failed yfinance batch can return the
    # right columns but zero usable rows, which poisons everything downstream.
    if prices.shape[1] < 2 or len(prices) < TRADING_DAYS:
        print(f"ERROR: insufficient price data for target universe "
              f"(shape={prices.shape}). yfinance may be rate-limited — "
              f"retry in a minute or clear ~/Library/Caches/py-yfinance.",
              file=sys.stderr)
        return 1

    daily = prices.pct_change().dropna()
    # Shrunk estimators (Ledoit-Wolf cov + Bayes-Stein means) instead of raw
    # sample moments — raw trailing means make max-Sharpe chase recent winners.
    try:
        from markowitz_optimizer import estimate_inputs
        annual_ret, annual_cov, shrink_info = estimate_inputs(daily)
        print(f"  [estimators] LW cov shrink={shrink_info['cov_shrink']:.3f}, "
              f"BS mean shrink={shrink_info['mean_shrink']:.3f}")
    except ImportError:
        annual_ret = daily.mean() * TRADING_DAYS
        annual_cov = daily.cov() * TRADING_DAYS

    if not args.no_mkv:
        w_opt, opt_metrics = optimize_max_sharpe(annual_ret, annual_cov, RISK_FREE_RATE)
        opt_w_dict = dict(zip(annual_ret.index, w_opt))
        frontier = generate_frontier(annual_ret, annual_cov, RISK_FREE_RATE)
        plot_weekly_frontier(
            frontier,
            current_pt=None,  # current portfolio isn't in target universe yet
            opt_pt=opt_metrics,
            outfile=Path("/Users/you/weekly_frontier.png"),
        )
    else:
        opt_w_dict = {s: 0.0 for s in universe}
        opt_metrics = {"return": np.nan, "volatility": np.nan, "sharpe": np.nan}

    alloc = compare_allocation(state, ROBINHOOD_TARGETS, opt_w_dict)
    buys = recommend_buys(state, ROBINHOOD_TARGETS, args.cash,
                          cash_is_new=not args.from_balance)

    prev_kpis = read_prev_kpis(xlsx_path)
    # Treat any same-day row as a draft (not a true "previous week") so
    # weekly_return and max_dd are computed against the prior Friday, not
    # against this morning's run. pandas may parse the Date column as
    # Timestamp or as str depending on cell format — normalize before compare.
    if prev_kpis is not None and "Date" in prev_kpis.columns:
        today = state.as_of.date()
        date_normalized = pd.to_datetime(prev_kpis["Date"], errors="coerce").dt.date
        prev_kpis = prev_kpis[date_normalized != today]
        if prev_kpis.empty:
            prev_kpis = None
    kpi = compute_kpis(state, prices, prev_kpis)

    print_report(state, alloc, buys, kpi, opt_metrics, args.cash)

    # Persist
    try:
        append_kpi_row(xlsx_path, kpi)
        print(f"\n  -> KPI row appended to {xlsx_path}  (tab: {KPI_SHEET})")
    except Exception as e:
        print(f"\n  WARNING: could not write to xlsx ({e}).")

    if not args.no_mkv:
        print(f"  -> Frontier chart saved to /Users/you/weekly_frontier.png")

    return 0


if __name__ == "__main__":
    sys.exit(main())
