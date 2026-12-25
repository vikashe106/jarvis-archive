"""
Sandbox position-sizing guardrail.

The $20 agentic sandbox (acct RH_SANDBOX_ACCOUNT) is the ONLY executable account, and
even there every trade needs human approval. This module sizes the *maximum*
position the sandbox should take given the active risk profile and the live
regime. It deliberately shrinks risk when markets are stressed.

It NEVER references or affects the taxable/Roth accounts — it only reads the
sandbox profile's max position fraction and scales it. Output is advisory.
"""

from __future__ import annotations

from dataclasses import dataclass

import investing_config as cfg


@dataclass
class SandboxSizing:
    max_position_frac: float       # fraction of sandbox equity per position
    max_position_dollars: float
    regime_factor: float           # multiplier applied to the base fraction
    reasons: list[str]


def size_position(sandbox_equity: float,
                  vix: float,
                  trend_score: int,
                  regime_label: str,
                  profile_key: str = "speculative_sandbox") -> SandboxSizing:
    """Compute the sandbox's max position size. Risk-off / high-VIX halves it;
    a strong, calm uptrend permits full size."""
    profile = cfg.PROFILES[profile_key]
    base = profile.max_sandbox_position
    factor = 1.0
    reasons: list[str] = []

    risk_off = ("risk-off" in regime_label.lower()
                or "recession" in regime_label.lower()
                or "defensive" in regime_label.lower())

    if vix > cfg.REGIME.vix_elevated or risk_off:
        factor *= 0.5
        reasons.append(f"VIX {vix:.0f}>{cfg.REGIME.vix_elevated:.0f} or risk-off "
                       f"regime -> halve max size")
    elif trend_score >= 3 and vix < cfg.REGIME.vix_calm:
        factor = 1.0
        reasons.append(f"strong trend ({trend_score}/4) + calm VIX {vix:.0f} "
                       f"-> full size permitted")
    else:
        factor *= 0.75
        reasons.append("mixed/transitional regime -> modestly reduced size")

    frac = round(base * factor, 4)
    return SandboxSizing(
        max_position_frac=frac,
        max_position_dollars=round(frac * sandbox_equity, 2),
        regime_factor=factor,
        reasons=reasons,
    )


def format_sizing(s: SandboxSizing, equity: float) -> str:
    lines = [f"  Sandbox equity: ${equity:,.2f}  (ISOLATED — never affects "
             f"taxable/Roth)",
             f"  Max position: {s.max_position_frac:.0%} = "
             f"${s.max_position_dollars:,.2f}  (regime factor {s.regime_factor:.2f})"]
    for r in s.reasons:
        lines.append(f"    - {r}")
    lines.append("  Every sandbox trade still requires explicit human approval.")
    return "\n".join(lines)


if __name__ == "__main__":
    print("Risk-off example (VIX 28):")
    print(format_sizing(size_position(20.0, 28, 1, "risk-off"), 20.0))
    print("\nRisk-on example (VIX 14, strong trend):")
    print(format_sizing(size_position(20.0, 14, 4, "risk-on"), 20.0))
