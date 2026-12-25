"""
Regime-conditional overlay.

Turns the live market_context signals (VIX, index trend, yield-curve slope,
universe momentum) into a *small* tilt away from the strategic target weights —
never a replacement. The whole point is humility: the overlay can only nudge,
and only when the signal is confident.

Hard guardrails (from investing_config.RegimeGuardrails):
  - max_deviation_pp : no sleeve moves more than this from its strategic weight
  - max_turnover     : total one-way turnover of the tilt is capped
  - min_confidence   : below this, the overlay returns the strategic weights
                       unchanged ("no change")
The tilt also respects the per-account max_weight cap and re-normalizes to 1.0.

This module computes a recommendation only. It never trades.
"""

from __future__ import annotations

from dataclasses import dataclass

import investing_config as cfg


@dataclass
class RegimeSignals:
    vix: float
    trend_score: int          # 0-4: SPY/QQQ above 50/200dma count
    curve_spread_pp: float    # 10y - 3m, in percentage points
    # momentum: ticker -> 3-month total return (decimal)
    momentum_3m: dict[str, float]


@dataclass
class RegimeResult:
    label: str
    action: str               # 'no change' | 'small tilt' | 'defensive tilt' | 'risk-on tilt' | 'cash/T-bill tilt'
    confidence: float
    rationale: str
    strategic_weights: dict[str, float]
    tilted_weights: dict[str, float]
    turnover: float


def classify(sig: RegimeSignals, g: cfg.RegimeGuardrails = cfg.REGIME) -> tuple[str, str, float, str]:
    """Return (label, action, confidence, rationale)."""
    risk_off = sig.vix >= g.vix_elevated
    calm = sig.vix < g.vix_calm
    uptrend = sig.trend_score >= 3
    downtrend = sig.trend_score <= 1
    inverted = sig.curve_spread_pp < g.curve_inverted_pp

    # Confidence scales with how many independent signals agree.
    if downtrend and risk_off:
        conf = 0.55 + min(0.35, (sig.vix - g.vix_elevated) / 100)
        if inverted:
            return ("recession-risk / risk-off", "cash/T-bill tilt",
                    min(conf + 0.1, 0.95),
                    f"Downtrend (score {sig.trend_score}/4), VIX {sig.vix:.0f} "
                    f"elevated, curve {'inverted' if inverted else 'normal'}.")
        return ("risk-off", "defensive tilt", conf,
                f"Downtrend (score {sig.trend_score}/4) + VIX {sig.vix:.0f}.")
    if uptrend and calm:
        return ("risk-on", "risk-on tilt", 0.6,
                f"Uptrend (score {sig.trend_score}/4), VIX {sig.vix:.0f} calm.")
    if uptrend and not risk_off:
        return ("constructive but choppy", "small tilt", 0.5,
                f"Uptrend but VIX {sig.vix:.0f} not calm — stay near strategic.")
    if inverted:
        return ("late-cycle caution", "defensive tilt", 0.55,
                f"Curve inverted ({sig.curve_spread_pp:+.2f}pp); trend mixed.")
    return ("mixed / transitional", "no change", 0.4,
            f"No clean signal (trend {sig.trend_score}/4, VIX {sig.vix:.0f}).")


def _apply_tilt(strategic: dict[str, float], action: str,
                g: cfg.RegimeGuardrails, max_weight: float) -> dict[str, float]:
    """Build tilted weights from the action, then clamp by guardrails."""
    w = dict(strategic)
    cash = [t for t in w if cfg.SECTOR_MAP.get(t) == "Cash"]
    growth = [t for t in w if cfg.SECTOR_MAP.get(t) in ("Tech", "Growth")]
    step = g.max_deviation_pp

    if action in ("defensive tilt", "cash/T-bill tilt") and cash:
        # Strength of conviction is expressed through confidence, NOT by
        # exceeding the deviation guardrail — so every action caps at `step`.
        take = step
        # shave proportionally from non-cash, add to cash
        noncash = [t for t in w if t not in cash]
        total_noncash = sum(w[t] for t in noncash) or 1.0
        moved = min(take, total_noncash)
        for t in noncash:
            w[t] -= moved * (w[t] / total_noncash)
        for t in cash:
            w[t] += moved / len(cash)
    elif action == "risk-on tilt" and growth and cash:
        take = min(step, sum(w[t] for t in cash))
        for t in cash:
            w[t] -= take * (w[t] / (sum(w[c] for c in cash) or 1.0))
        for t in growth:
            w[t] += take / len(growth)
    elif action == "small tilt" and growth and cash:
        take = min(step / 2, sum(w[t] for t in cash))
        for t in cash:
            w[t] -= take * (w[t] / (sum(w[c] for c in cash) or 1.0))
        for t in growth:
            w[t] += take / len(growth)
    # 'no change' -> untouched

    # Clamp to cap (non-exempt) and renormalize.
    for t in w:
        if t not in cfg.CAP_EXEMPT:
            w[t] = max(cfg.MIN_WEIGHT, min(w[t], max_weight))
    s = sum(w.values()) or 1.0
    return {t: v / s for t, v in w.items()}


def guardrails_for(profile: cfg.RiskProfile) -> cfg.RegimeGuardrails:
    """Build regime guardrails from a risk profile. Aggressive profiles permit
    larger deviations and turnover; conservative profiles permit less."""
    return cfg.RegimeGuardrails(
        max_deviation_pp=profile.max_regime_deviation_pp,
        max_turnover=max(0.15, profile.max_regime_deviation_pp * 1.5),
        min_confidence=cfg.REGIME.min_confidence,
        vix_calm=cfg.REGIME.vix_calm,
        vix_elevated=cfg.REGIME.vix_elevated,
        curve_inverted_pp=cfg.REGIME.curve_inverted_pp,
    )


def recommend(strategic: dict[str, float], sig: RegimeSignals,
              account: str = "robinhood_taxable",
              g: cfg.RegimeGuardrails | None = None,
              profile: cfg.RiskProfile | None = None) -> RegimeResult:
    # Profile drives the guardrails (deviation/turnover scale with risk appetite).
    if profile is not None and g is None:
        g = guardrails_for(profile)
    elif g is None:
        g = cfg.REGIME

    label, action, conf, why = classify(sig, g)
    max_w = cfg.ACCOUNTS[account].max_weight if account in cfg.ACCOUNTS else cfg.MAX_WEIGHT

    # Profile gate: if the profile disallows regime tilts, hold strategic.
    if profile is not None and not profile.allow_regime_tilts:
        return RegimeResult(label, "no change", conf,
                            why + "  Profile disallows regime tilts: holding strategic.",
                            dict(strategic), dict(strategic), 0.0)

    # Below-confidence -> force no change (humility guardrail).
    if conf < g.min_confidence:
        action = "no change"
        why += f"  Confidence {conf:.2f} < {g.min_confidence:.2f}: holding strategic."

    tilted = (dict(strategic) if action == "no change"
              else _apply_tilt(strategic, action, g, max_w))

    # Enforce per-sleeve max deviation guardrail, then renormalize.
    if action != "no change":
        tilted = {t: min(max(tilted[t], strategic[t] - g.max_deviation_pp),
                         strategic[t] + g.max_deviation_pp) for t in tilted}
        s = sum(tilted.values()) or 1.0
        tilted = {t: v / s for t, v in tilted.items()}

    turnover = 0.5 * sum(abs(tilted.get(t, 0) - strategic.get(t, 0))
                         for t in set(tilted) | set(strategic))

    # Turnover guardrail: if a tilt exceeds the cap, scale it back toward
    # strategic until it fits (linear blend keeps weights valid).
    if turnover > g.max_turnover and turnover > 0:
        blend = g.max_turnover / turnover
        tilted = {t: strategic[t] + blend * (tilted.get(t, 0) - strategic[t])
                  for t in strategic}
        s = sum(tilted.values()) or 1.0
        tilted = {t: v / s for t, v in tilted.items()}
        turnover = 0.5 * sum(abs(tilted[t] - strategic[t]) for t in strategic)
        why += f"  (tilt scaled to respect {g.max_turnover:.0%} turnover cap)"

    return RegimeResult(label, action, conf, why, dict(strategic), tilted, turnover)


def format_result(r: RegimeResult) -> str:
    lines = [f"  Regime: {r.label}   |   Action: {r.action.upper()}   "
             f"|   Confidence: {r.confidence:.2f}",
             f"  {r.rationale}"]
    if r.action != "no change":
        lines.append(f"  Tilt (turnover {r.turnover:.1%}, max dev "
                     f"{cfg.REGIME.max_deviation_pp:.0%}):")
        for t in r.strategic_weights:
            d = r.tilted_weights[t] - r.strategic_weights[t]
            if abs(d) >= 0.005:
                lines.append(f"    {t:<6} {r.strategic_weights[t]:>5.1%} -> "
                             f"{r.tilted_weights[t]:>5.1%}  ({d*100:+.1f}pp)")
        lines.append("  Overlay is advisory; deploy via new-cash buys, human approval.")
    else:
        lines.append("  -> Hold strategic targets. No tilt recommended.")
    return "\n".join(lines)


if __name__ == "__main__":
    # Demo with a risk-off example
    sig = RegimeSignals(vix=28, trend_score=1, curve_spread_pp=-0.2,
                        momentum_3m={"QQQ": -0.05, "XLE": 0.02})
    res = recommend(cfg.TAXABLE.targets, sig)
    print(format_result(res))
