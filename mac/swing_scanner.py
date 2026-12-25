"""
Swing setup scanner + Swing Setup Score.

Ranks tickers for near-term swing trades from real OHLCV. The Swing Setup
Score (0-100) is SEPARATE from any long-term composite — it measures
trend-aligned, non-chasing, risk-controlled setup quality RIGHT NOW.

Score weights:
  market regime alignment 15 | sector alignment 10 | stock momentum 20 |
  relative strength 15 | volume confirmation 10 | entry quality 10 |
  catalyst support 10 | risk/reward quality 10
Penalties: stale data, overextended/chase, earnings risk, poor liquidity,
weak regime, RR below threshold, relative weakness.

Everything is computed from data passed in (testable). `scan()` fetches live.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import swing_indicators as ind
import swing_config as scfg

# --------------------------------------------------------------------------- #
# Score weights — base, with optional calibrated override.
# swing_calibration.py writes ~/.swing_score_weights.json via --apply-suggestion;
# this is where that file is actually consumed. If it's absent or malformed we
# silently fall back to BASE_SCORE_WEIGHTS (current behaviour preserved).
# --------------------------------------------------------------------------- #
BASE_SCORE_WEIGHTS = {"market_regime": 15, "sector": 10, "momentum": 20,
                      "rel_strength": 15, "volume": 10, "entry_quality": 10,
                      "catalyst": 10, "risk_reward": 10}
SCORE_WEIGHTS_FILE = Path.home() / ".swing_score_weights.json"
_WEIGHTS_CACHE: tuple[float, dict] | None = None   # (mtime, weights)


def load_score_weights(path: Path | None = None) -> dict:
    """Return the active score weights. Reads the calibrated file when present
    and valid (all 8 components, numeric); otherwise the base weights. Cached
    by mtime for the canonical path so a scan of ~160 names reads disk once."""
    global _WEIGHTS_CACHE
    is_default = path is None
    path = path or SCORE_WEIGHTS_FILE
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return dict(BASE_SCORE_WEIGHTS)
    if is_default and _WEIGHTS_CACHE is not None and _WEIGHTS_CACHE[0] == mtime:
        return dict(_WEIGHTS_CACHE[1])
    try:
        payload = json.loads(path.read_text())
        w = payload.get("weights", payload)        # accept {weights:{...}} or raw
        if not all(k in w for k in BASE_SCORE_WEIGHTS):
            raise ValueError("calibrated weights missing components")
        w = {k: float(w[k]) for k in BASE_SCORE_WEIGHTS}
    except Exception:
        return dict(BASE_SCORE_WEIGHTS)
    if is_default:
        _WEIGHTS_CACHE = (mtime, w)
    return dict(w)


# --------------------------------------------------------------------------- #
# Per-name historical alpha (written by swing_backtest.py --full). Names whose
# swing-timing rule has historically LOST to buy-and-hold (negative alpha vs
# matched-window SPY, e.g. PYPL) get a score penalty — the backtest's hardest
# lesson becomes a live filter. Absent/immature -> no effect.
# --------------------------------------------------------------------------- #
NAME_ALPHA_FILE = Path.home() / ".swing_name_alpha.json"
MIN_NAME_ALPHA_N = 30           # need this many trades before trusting a name
NEG_ALPHA_THRESH = -0.002       # alpha ≤ -0.2%/trade => timing actively hurt
_NAME_ALPHA_CACHE: tuple[float, dict] | None = None


def load_name_alpha(path: Path | None = None) -> dict:
    """Return {ticker: {alpha, n}} from the persisted backtest, or {} if
    absent/malformed (so callers can .get safely)."""
    global _NAME_ALPHA_CACHE
    is_default = path is None
    path = path or NAME_ALPHA_FILE
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if is_default and _NAME_ALPHA_CACHE is not None and _NAME_ALPHA_CACHE[0] == mtime:
        return dict(_NAME_ALPHA_CACHE[1])
    try:
        names = json.loads(path.read_text()).get("names", {})
        if not isinstance(names, dict):
            raise ValueError("bad name-alpha file")
    except Exception:
        return {}
    if is_default:
        _NAME_ALPHA_CACHE = (mtime, names)
    return dict(names)


@dataclass
class SwingCandidate:
    ticker: str
    score: float
    direction: str                  # long|short|watch|avoid
    setup_type: str
    conviction: str                 # high|good|watch|weak|avoid
    chase_risk: bool
    last: float
    atr: float
    entry_zone: tuple[float, float]
    stop: float
    target1: float
    target2: float
    risk_reward: float
    do_not_buy_above: float
    avg_dollar_volume: float
    rsi: float
    adx: float
    rel_strength: float
    dist_from_high: float
    fresh: bool
    components: dict = field(default_factory=dict)
    penalties: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    catalyst: object = None         # swing_catalysts.Catalyst | None
    sector_group: str = "other"    # coarse diversity bucket (from SECTOR_GROUP)


def compute_features(ohlcv: pd.DataFrame, bench: pd.Series,
                     sector: pd.Series | None) -> dict:
    c = ohlcv["Close"].dropna()
    h = ohlcv.get("High", c); l = ohlcv.get("Low", c)
    v = ohlcv.get("Volume", pd.Series(index=c.index, dtype=float))
    last = float(c.iloc[-1])
    s20, s50, s200 = ind.sma(c, 20), ind.sma(c, 50), ind.sma(c, 200)
    atr_ = ind.atr(h, l, c)
    rs_spy = ind.relative_strength(c, bench, 63)
    rs_sec = ind.relative_strength(c, sector, 21) if sector is not None else float("nan")
    macd_ = ind.macd(c)
    return {
        "last": last, "s20": s20, "s50": s50, "s200": s200, "atr": atr_,
        "rsi": ind.rsi(c), "adx": ind.adx(h, l, c),
        "macd_hist": macd_["hist"],
        "ret5": ind.trailing_return(c, 5), "ret20": ind.trailing_return(c, 20),
        "ret50": ind.trailing_return(c, 50),
        "rs_spy": rs_spy, "rs_sec": rs_sec,
        "vol_ratio": ind.volume_ratio(v) if not v.dropna().empty else float("nan"),
        "dist_high": ind.dist_from_high(c),
        "high20": float(c.tail(20).max()), "low10": float(c.tail(10).min()),
        "avg_dollar_vol": float((c.tail(20) * v.tail(20)).mean())
        if not v.dropna().empty else float("nan"),
        "above20": last > s20, "above50": last > s50, "above200": last > s200,
        "atr_above_20dma": (last - s20) / atr_ if atr_ and not np.isnan(atr_) else float("nan"),
    }


def classify_setup(f: dict) -> tuple[str, bool]:
    """Return (setup_type, chase_risk)."""
    last, s20, s50, s200 = f["last"], f["s20"], f["s50"], f["s200"]
    rsi_, ext = f["rsi"], f["atr_above_20dma"]
    overext = (not np.isnan(rsi_) and rsi_ > 80) or (not np.isnan(ext) and ext > 3.0)
    if f["above50"] is False and f["above200"] is False and f["ret20"] < 0:
        return "breakdown", False
    if overext:
        return "overextended", True
    if last >= f["high20"] * 0.995 and f["above50"]:
        return "breakout", ext > 2.0 if not np.isnan(ext) else False
    if f["above50"] and f["above200"] and not np.isnan(rsi_) and 40 <= rsi_ <= 58 \
            and not np.isnan(ext) and ext < 1.0:
        return "pullback_in_uptrend", False
    if f["above50"] and not f["above200"] and f["ret20"] > 0:
        return "ma_reclaim", False
    if f["above50"] and not np.isnan(f["rs_spy"]) and f["rs_spy"] > 0.05:
        return "rs_leader", False
    if f["above50"]:
        return "consolidation", False
    return "no_setup", False


def _structural_levels(f: dict, profile: scfg.SwingProfile) -> dict:
    last, atr_ = f["last"], f["atr"]
    if np.isnan(atr_) or atr_ <= 0:
        return {}
    # Stop: below the lower of (10-bar swing low, 1.5 ATR), structural.
    stop = min(f["low10"], last - 1.5 * atr_)
    risk = last - stop
    if risk <= 0:
        return {}
    # Targets: ATR-multiple measured move; T1 conservative, T2 aggressive.
    target1 = last + 2.0 * risk
    target2 = last + 3.0 * risk
    rr = (target1 - last) / risk
    # Entry zone: prefer a slight pullback / retest, not a chase.
    entry_low = max(stop + 0.5 * risk, last - 0.5 * atr_)
    entry_high = last + 0.25 * atr_
    return {"stop": stop, "risk": risk, "target1": target1, "target2": target2,
            "rr": rr, "entry_low": entry_low, "entry_high": entry_high,
            "do_not_buy_above": last + 1.0 * atr_}


def score_features(f: dict, setup: str, chase: bool, lvl: dict, direction: str,
                   *, long_permission: str, short_permission: str = "blocked",
                   profile: scfg.SwingProfile, weights: dict | None = None,
                   catalyst=None, earnings_days: int | None = None,
                   fresh: bool = True, name_alpha_info: dict | None = None,
                   ) -> tuple[float, dict, list, list, str]:
    """Pure component scoring + caps. Returns (score, comp, penalties, notes,
    direction). This is the SINGLE source of the Swing Setup Score math — both
    the live scanner (score_candidate) and the historical backtest call it, so
    the backtested score cannot drift from the live score. Inputs are scalar
    features (one point in time), so it has no look-ahead and no network.
    """
    comp, penalties, notes = {}, [], []

    # --- component sub-scores (0..1) ---
    perm = long_permission if direction != "short" else short_permission
    comp["market_regime"] = {"allowed": 1.0, "reduced": 0.5, "blocked": 0.0}.get(perm, 0.3)
    # sector (rs_sec is NaN when no sector series was available)
    if not np.isnan(f["rs_sec"]):
        comp["sector"] = float(np.clip(0.5 + f["rs_sec"] * 4, 0, 1))
    else:
        comp["sector"] = 0.5
    # stock momentum
    mom = np.mean([
        1.0 if f["above20"] else 0.0, 1.0 if f["above50"] else 0.0,
        1.0 if f["above200"] else 0.0,
        1.0 if (not np.isnan(f["macd_hist"]) and f["macd_hist"] > 0) else 0.0,
        float(np.clip((f["adx"] - 15) / 25, 0, 1)) if not np.isnan(f["adx"]) else 0.3,
        float(np.clip(f["ret20"] * 5 + 0.5, 0, 1)) if not np.isnan(f["ret20"]) else 0.3,
    ])
    comp["momentum"] = float(mom)
    # relative strength
    comp["rel_strength"] = float(np.clip(0.5 + f["rs_spy"] * 3, 0, 1)) \
        if not np.isnan(f["rs_spy"]) else 0.4
    if not np.isnan(f["rs_spy"]) and f["rs_spy"] < 0:
        penalties.append("relative weakness vs SPY")
    # volume confirmation
    comp["volume"] = float(np.clip((f["vol_ratio"] - 0.8) / 0.7, 0, 1)) \
        if not np.isnan(f["vol_ratio"]) else 0.4
    # entry quality (not chasing)
    ext = f["atr_above_20dma"]
    if np.isnan(ext):
        comp["entry_quality"] = 0.4
    else:
        comp["entry_quality"] = float(np.clip(1.0 - max(ext, 0) / 3.0, 0, 1))
    if chase:
        penalties.append("chase risk — price extended above base")
    # catalyst (real earnings + news/sentiment when a Catalyst is provided)
    if catalyst is not None:
        import swing_catalysts as scat
        comp["catalyst"], cpen, cnotes = scat.catalyst_component(
            catalyst, profile.allow_earnings_trades)
        penalties += cpen
        notes += cnotes
    elif earnings_days is not None and 0 <= earnings_days <= 5:
        if not profile.allow_earnings_trades:
            comp["catalyst"] = 0.0
            penalties.append(f"earnings in {earnings_days}d — not allowed this profile")
        else:
            comp["catalyst"] = 0.4
            notes.append(f"earnings in {earnings_days}d — elevated risk")
    else:
        comp["catalyst"] = 0.5
        notes.append("catalyst/news layer not fetched for this candidate")
    # risk/reward quality
    rr = lvl.get("rr", float("nan"))
    if np.isnan(rr):
        comp["risk_reward"] = 0.0
        penalties.append("no valid ATR/stop structure")
    else:
        comp["risk_reward"] = float(np.clip(rr / 3.0, 0, 1))
        if rr < profile.min_risk_reward:
            penalties.append(f"R:R {rr:.1f} below profile min {profile.min_risk_reward}")

    weights = weights or load_score_weights()
    raw = sum(comp[k] * weights[k] for k in BASE_SCORE_WEIGHTS)

    # hard penalties (capping)
    if not fresh:
        penalties.append("STALE data — no buy-now; watchlist only")
        raw = min(raw, 55)
    if not np.isnan(f["avg_dollar_vol"]) and f["avg_dollar_vol"] < profile.min_avg_dollar_volume:
        penalties.append("below liquidity floor")
        raw = min(raw, 60)
    if long_permission == "blocked" and direction == "long":
        direction = "watch"; raw = min(raw, 50)
        penalties.append("market regime blocks new longs")
    # Per-name historical-alpha penalty: if this name's swing-timing rule has
    # lost to buy-and-hold over a meaningful sample, it can't be high-conviction.
    if (name_alpha_info and name_alpha_info.get("n", 0) >= MIN_NAME_ALPHA_N
            and name_alpha_info.get("alpha", 1.0) <= NEG_ALPHA_THRESH):
        penalties.append(f"negative historical swing alpha "
                         f"({name_alpha_info['alpha']:+.2%}/trade, "
                         f"n={name_alpha_info['n']}) — timing has lost to "
                         f"buy-and-hold on this name")
        raw = min(raw, 70)

    score = float(round(max(0, min(raw, 100)), 1))
    return score, comp, penalties, notes, direction


def score_candidate(ticker: str, ohlcv: pd.DataFrame, bench: pd.Series,
                    sector: pd.Series | None, market_bias,
                    profile: scfg.SwingProfile,
                    earnings_days: int | None = None,
                    quote_fresh: bool = True,
                    catalyst=None,
                    weights: dict | None = None,
                    name_alpha: dict | None = None) -> SwingCandidate:
    f = compute_features(ohlcv, bench, sector)
    setup, chase = classify_setup(f)
    lvl = _structural_levels(f, profile)
    as_of = ohlcv["Close"].dropna().index[-1]
    fresh = quote_fresh and (datetime.today().date() - pd.Timestamp(as_of).date()).days <= 4

    notes = []

    # Direction from setup + market permission.
    long_ok = market_bias.long_permission != "blocked"
    # SHORT (research-only): permitted only if the profile enables shorts AND
    # the market allows shorts AND there is real bearish alignment / severe
    # relative weakness — never short a strong tape just because price is high.
    short_ok = (profile.allow_shorts
                and market_bias.short_permission != "blocked"
                and market_bias.bias in ("bearish", "choppy"))
    severe_weak = (not np.isnan(f["rs_spy"]) and f["rs_spy"] < -0.10)
    if setup == "breakdown" and short_ok and (severe_weak or not f["above200"]):
        direction = "short"
        notes.append("SHORT research-only: bearish/sector-weak alignment. "
                     "Borrow availability NOT checked (assume unavailable).")
    elif setup in ("breakdown",):
        direction = "avoid"
    elif setup == "overextended":
        direction = "watch"; notes.append("extended — wait for pullback")
    elif setup in ("breakout", "pullback_in_uptrend", "ma_reclaim",
                   "rs_leader", "consolidation") and long_ok:
        direction = "long"
    else:
        direction = "watch"

    # All component scoring + caps live in score_features (shared with the
    # backtest so the live and historical scores can never diverge).
    na = name_alpha if name_alpha is not None else load_name_alpha()
    na_info = na.get(ticker) if na else None
    score, comp, sf_pen, sf_notes, direction = score_features(
        f, setup, chase, lvl, direction,
        long_permission=market_bias.long_permission,
        short_permission=market_bias.short_permission,
        profile=profile, weights=weights, catalyst=catalyst,
        earnings_days=earnings_days, fresh=fresh, name_alpha_info=na_info)
    penalties = sf_pen
    notes += sf_notes
    rr = lvl.get("rr", float("nan"))

    if score >= 85:
        conviction = "high"
    elif score >= 75:
        conviction = "good"
    elif score >= 65:
        conviction = "watch"
    elif score >= 50:
        conviction = "weak"
    else:
        conviction = "avoid"
    if direction == "avoid":
        conviction = "avoid"

    return SwingCandidate(
        ticker=ticker, score=score, direction=direction, setup_type=setup,
        conviction=conviction, chase_risk=chase, last=f["last"], atr=f["atr"],
        entry_zone=(round(lvl.get("entry_low", f["last"]), 2),
                    round(lvl.get("entry_high", f["last"]), 2)),
        stop=round(lvl.get("stop", float("nan")), 2),
        target1=round(lvl.get("target1", float("nan")), 2),
        target2=round(lvl.get("target2", float("nan")), 2),
        risk_reward=round(rr, 2) if not np.isnan(rr) else float("nan"),
        do_not_buy_above=round(lvl.get("do_not_buy_above", float("nan")), 2),
        avg_dollar_volume=f["avg_dollar_vol"], rsi=round(f["rsi"], 1) if not np.isnan(f["rsi"]) else float("nan"),
        adx=round(f["adx"], 1) if not np.isnan(f["adx"]) else float("nan"),
        rel_strength=round(f["rs_spy"], 4) if not np.isnan(f["rs_spy"]) else float("nan"),
        dist_from_high=round(f["dist_high"], 4) if not np.isnan(f["dist_high"]) else float("nan"),
        fresh=fresh, components={k: round(v, 2) for k, v in comp.items()},
        penalties=penalties, notes=notes, catalyst=catalyst,
    )


# --------------------------------------------------------------------------- #
# Live scan
# --------------------------------------------------------------------------- #

SECTOR_FOR = {
    # Semis & AI hardware → SMH
    "NVDA": "SMH", "AMD": "SMH", "AVGO": "SMH", "SMH": "SMH",
    "MU": "SMH", "QCOM": "SMH", "AMAT": "SMH", "LRCX": "SMH",
    "KLAC": "SMH", "MRVL": "SMH", "ARM": "SMH", "TSM": "SMH",
    "ASML": "SMH", "ON": "SMH", "SMCI": "SMH",
    "MPWR": "SMH", "MCHP": "SMH", "TER": "SMH", "ENTG": "SMH",
    "ADI": "SMH", "NXPI": "SMH", "CDNS": "SMH", "SNPS": "SMH",
    # Software, cloud, cybersecurity → XLK
    "MSFT": "XLK", "AAPL": "XLK", "META": "XLK", "GOOGL": "XLK",
    "AMZN": "XLK", "NFLX": "XLK", "TSLA": "XLK", "PLTR": "XLK",
    "HUBS": "XLK", "MDB": "XLK", "VEEV": "XLK",
    "CRM": "XLK", "NOW": "XLK", "ORCL": "XLK", "ADBE": "XLK",
    "INTU": "XLK", "WDAY": "XLK",
    "CRWD": "XLK", "PANW": "XLK", "ZS": "XLK", "NET": "XLK",
    "FTNT": "XLK", "OKTA": "XLK", "CYBR": "XLK", "S": "XLK",
    "APP": "XLK", "TTD": "XLK", "SNOW": "XLK", "DDOG": "XLK",
    "AFRM": "XLK", "UPST": "XLK",
    # Consumer discretionary → XLY
    "UBER": "XLY", "ABNB": "XLY", "DASH": "XLY", "SHOP": "XLY",
    "BKNG": "XLY", "NKE": "XLY", "ONON": "XLY", "DKNG": "XLY",
    "LYFT": "XLY",
    "LULU": "XLY", "CELH": "XLY", "CAVA": "XLY", "COST": "XLY",
    "MNST": "XLY", "ELF": "XLY", "WING": "XLY", "RCL": "XLY",
    "RIVN": "XLY", "NIO": "XLY", "ACHR": "XLY", "JOBY": "XLY",
    # Communication services → XLC
    "DIS": "XLC", "TTWO": "XLC", "EA": "XLC", "RBLX": "XLC",
    "SPOT": "XLC", "ROKU": "XLC", "PINS": "XLC", "DUOL": "XLC",
    # Industrials → XLI
    "CAT": "XLI", "DE": "XLI", "URI": "XLI", "PWR": "XLI",
    "HON": "XLI", "ETN": "XLI", "CARR": "XLI", "ODFL": "XLI",
    "FAST": "XLI", "FDX": "XLI", "GE": "XLI", "AXON": "XLI",
    # Aerospace & defense → ITA
    "LMT": "ITA", "NOC": "ITA", "RTX": "ITA", "GD": "ITA",
    "TDG": "ITA", "HEICO": "ITA", "RKLB": "ITA",
    # Materials → XLB
    "FCX": "XLB", "NEM": "XLB", "MP": "XLB", "AA": "XLB", "ALB": "XLB",
    # Real estate / digital infra → XLRE
    "EQIX": "XLRE", "AMT": "XLRE", "DLR": "XLRE", "PLD": "XLRE",
    # Sector ETFs (self-referential)
    "XLE": "XLE", "XLF": "XLF", "XLV": "XLV",
    "XLK": "XLK", "XLY": "XLY", "XLC": "XLC",
    "XLI": "XLI", "XLB": "XLB", "XLRE": "XLRE",
    # Healthcare / biotech → XLV
    "LLY": "XLV", "NVO": "XLV", "MRNA": "XLV", "REGN": "XLV",
    "ISRG": "XLV", "HIMS": "XLV", "VRTX": "XLV", "ABBV": "XLV",
    "AMGN": "XLV", "GILD": "XLV", "UNH": "XLV", "DXCM": "XLV",
    "NTRA": "XLV", "TMO": "XLV", "DHR": "XLV", "IDXX": "XLV",
    # Financials → XLF
    "JPM": "XLF", "GS": "XLF", "V": "XLF", "MA": "XLF",
    "PYPL": "XLF", "SQ": "XLF", "MS": "XLF", "BAC": "XLF",
    "AXP": "XLF", "COF": "XLF", "SCHW": "XLF", "BX": "XLF",
    "MSCI": "XLF", "SPGI": "XLF", "HOOD": "XLF", "SOFI": "XLF",
    "COIN": "XLF",
    # Energy → XLE
    "XOM": "XLE", "CVX": "XLE", "OXY": "XLE", "COP": "XLE",
    "EOG": "XLE", "FANG": "XLE", "LNG": "XLE", "HAL": "XLE",
    "SLB": "XLE", "DVN": "XLE",
    # Intentionally unmapped (no clean single-sector ETF):
    #   MELI, SE, PDD  — international e-commerce (XLY is US-centric)
    #   MSTR           — effectively a Bitcoin proxy, not a software company
    #   IONQ           — pre-revenue quantum; no covering ETF
}


def diversify(
    cands: list[SwingCandidate],
    max_per_sector: int = 2,
) -> list[SwingCandidate]:
    """Reorder scored candidates so no sector occupies more than
    max_per_sector consecutive top slots.

    Uses a greedy pass: take the highest-scoring candidate whose sector
    count is below the current cap; when all remaining candidates are in
    full sectors, relax the cap by one and retry.  Scores are never
    modified — only the display order changes.

    Requires candidates to have sector_group set (done by scan()).
    """
    result: list[SwingCandidate] = []
    counts: dict[str, int] = {}
    remaining = list(cands)   # already sorted by score descending
    cap = max_per_sector

    while remaining:
        placed = False
        for i, c in enumerate(remaining):
            if counts.get(c.sector_group, 0) < cap:
                result.append(remaining.pop(i))
                counts[c.sector_group] = counts.get(c.sector_group, 0) + 1
                placed = True
                break
        if not placed:
            cap += 1   # every remaining sector is full — relax and retry

    return result


def _download_frames(tickers, start, end, chunk: int = 120) -> dict:
    """Chunked yfinance download -> {ticker: OHLCV df}. Chunking keeps large
    (S&P 500-scale) universes robust: a failed/rate-limited chunk drops only its
    own names, not the whole scan. Per-name parse failures are skipped."""
    import yfinance as yf
    frames = {}
    ts = sorted(set(tickers))
    cols = ["Open", "High", "Low", "Close", "Volume"]
    for i in range(0, len(ts), chunk):
        batch = ts[i:i + chunk]
        try:
            raw = yf.download(batch, start=start, end=end, auto_adjust=True,
                              progress=False, threads=False, group_by="ticker")
        except Exception:
            continue
        for s in batch:
            try:
                if len(batch) > 1:
                    sub = raw[s]
                else:
                    # single-ticker downloads can come back with flat columns OR
                    # a (ticker, field) MultiIndex depending on yfinance version —
                    # normalize to flat field columns either way.
                    sub = raw.copy()
                    if getattr(sub.columns, "nlevels", 1) > 1:
                        sub.columns = sub.columns.get_level_values(-1)
                df = sub[cols].dropna(how="all")
                if not df.empty:
                    frames[s] = df
            except Exception:
                continue
    return frames


def scan(watchlist: list[str] | None = None,
         profile: scfg.SwingProfile | None = None,
         with_catalysts: int = 6,
         diversity_cap: int = 2,
         resolve_sectors: bool = True) -> tuple[list[SwingCandidate], object]:
    """Scan a watchlist. Catalysts are fetched only for the top
    `with_catalysts` technical names (to respect the Alpha Vantage daily
    quota), then those are re-scored with the real catalyst component.

    diversity_cap: max candidates per sector_group in the ranked output
      (0 disables diversity reordering).
    resolve_sectors: for names NOT in the static SECTOR_FOR map, look up their
      sector ETF via sector_resolver (cached) so the sector-RS component stays
      REAL on a large/arbitrary universe (S&P 500-scale). Names already in
      SECTOR_FOR cost zero network.
    """
    import market_bias as mb
    import sector_resolver as srez
    watchlist = watchlist or scfg.DEFAULT_WATCHLIST
    profile = profile or scfg.get_active_swing_profile()
    bias = mb.fetch()

    # Sector ETF per name: precise static map first, resolver for the rest.
    unmapped = [s for s in watchlist if s not in SECTOR_FOR]
    resolved = srez.resolve_many(unmapped) if (resolve_sectors and unmapped) else {}
    def sec_etf_for(sym):
        return SECTOR_FOR.get(sym) or resolved.get(sym)

    sector_etfs = {e for e in (sec_etf_for(s) for s in watchlist) if e}
    need = set(watchlist) | {"SPY", "QQQ"} | sector_etfs
    end = datetime.today(); start = end - timedelta(days=400)
    frames = _download_frames(sorted(need), start, end)

    def ohlcv(sym):
        df = frames.get(sym)
        return df if (df is not None and not df.empty) else None

    spy = ohlcv("SPY")["Close"] if ohlcv("SPY") is not None else pd.Series(dtype=float)
    out = []
    for sym in watchlist:
        df = ohlcv(sym)
        if df is None or len(df) < 60:
            continue
        sec_sym = sec_etf_for(sym)
        sec = ohlcv(sec_sym)["Close"] if sec_sym and ohlcv(sec_sym) is not None else None
        out.append((sym, df, sec, score_candidate(sym, df, spy, sec, bias, profile)))
    out.sort(key=lambda x: x[3].score, reverse=True)

    # Second pass: fetch real catalysts for the top technical names only, then
    # re-score them with the catalyst component (quota-safe).
    if with_catalysts > 0:
        import swing_catalysts as scat
        for i in range(min(with_catalysts, len(out))):
            sym, df, sec, _ = out[i]
            try:
                cat = scat.get_catalyst(sym)
            except Exception:
                cat = None
            out[i] = (sym, df, sec,
                      score_candidate(sym, df, spy, sec, bias, profile, catalyst=cat))
        out.sort(key=lambda x: x[3].score, reverse=True)

    # Stamp sector_group: curated group first, else the resolved sector ETF
    # (so diversity reordering still buckets big-universe names), else "other".
    for _, _, _, cand in out:
        cand.sector_group = (scfg.SECTOR_GROUP.get(cand.ticker)
                             or sec_etf_for(cand.ticker) or "other")

    cands = [x[3] for x in out]
    if diversity_cap > 0:
        cands = diversify(cands, max_per_sector=diversity_cap)
    return cands, bias


def format_scan(cands: list[SwingCandidate], top: int = 10) -> str:
    lines = [f"  {'Tkr':<6}{'Score':>6}{'Dir':>6}  {'Setup':<20}{'R:R':>5}"
             f"{'RSI':>5}{'RS':>7}  {'Sector':<10}Conv"]
    lines.append("  " + "-" * 80)
    for c in cands[:top]:
        rr = f"{c.risk_reward:.1f}" if not np.isnan(c.risk_reward) else " n/a"
        rs = f"{c.rel_strength:+.2f}" if not np.isnan(c.rel_strength) else "  n/a"
        rsi_ = f"{c.rsi:.0f}" if not np.isnan(c.rsi) else "n/a"
        lines.append(f"  {c.ticker:<6}{c.score:>6.1f}{c.direction:>6}  "
                     f"{c.setup_type:<20}{rr:>5}{rsi_:>5}{rs:>7}  "
                     f"{c.sector_group:<10}{c.conviction}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    import market_bias as mb
    wl = None
    if "--sp500" in sys.argv:
        import universe
        import sector_resolver as srez
        wl = universe.load_sp500()
        if wl:
            seeded = srez.seed_from_gics(universe.sp500_sectors())
            print(f"Scanning S&P 500: {len(wl)} names "
                  f"(seeded {seeded} sectors from CSV — no per-name .info calls)")
        else:
            print("S&P 500 unavailable (network) — using default watchlist.")
            wl = None
    cands, bias = scan(watchlist=wl)
    print(mb.format_bias(bias)); print()
    print(format_scan(cands, top=15))
