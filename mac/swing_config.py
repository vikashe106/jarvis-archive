"""
Swing-trading strategy config — SEPARATE from the long-term allocation config
(investing_config.py). This governs the swing-trading research terminal:
risk-per-trade, position limits, loss circuit-breakers, and what kinds of
trades each profile permits.

Philosophy: "higher upside = controlled risk PER TRADE, not reckless size."
Main accounts stay manual-execution-only; the sandbox is isolated and every
proposal still requires human approval. Nothing here trades.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SwingProfile:
    name: str
    risk_per_trade_low: float       # fraction of bankroll risked at stop
    risk_per_trade_high: float
    max_position_pct: float         # max position as fraction of bankroll
    max_open_positions: int
    max_sector_concentration: float
    max_total_open_risk: float      # sum of per-trade risk across open trades
    max_weekly_loss: float          # circuit breaker
    max_daily_loss: float
    max_drawdown_pause: float       # pause new entries past this drawdown
    min_risk_reward: float
    min_avg_dollar_volume: float    # liquidity floor
    allow_shorts: bool
    allow_options: bool
    allow_earnings_trades: bool
    allow_speculative_smallcaps: bool
    sandbox_only: bool
    main_account_eligible: bool
    description: str = ""


SWING_PROFILES: dict[str, SwingProfile] = {
    "conservative_swing": SwingProfile(
        name="Conservative Swing",
        risk_per_trade_low=0.0025, risk_per_trade_high=0.0075,
        max_position_pct=0.10, max_open_positions=3,
        max_sector_concentration=0.30, max_total_open_risk=0.02,
        max_weekly_loss=0.03, max_daily_loss=0.02, max_drawdown_pause=0.10,
        min_risk_reward=2.5, min_avg_dollar_volume=5e6,
        allow_shorts=False, allow_options=False, allow_earnings_trades=False,
        allow_speculative_smallcaps=False, sandbox_only=False,
        main_account_eligible=True,
        description="Tight risk, only the cleanest setups, no earnings/shorts."),
    "balanced_swing": SwingProfile(
        name="Balanced Swing",
        risk_per_trade_low=0.005, risk_per_trade_high=0.010,
        max_position_pct=0.15, max_open_positions=4,
        max_sector_concentration=0.35, max_total_open_risk=0.03,
        max_weekly_loss=0.05, max_daily_loss=0.03, max_drawdown_pause=0.12,
        min_risk_reward=2.0, min_avg_dollar_volume=3e6,
        allow_shorts=False, allow_options=False, allow_earnings_trades=False,
        allow_speculative_smallcaps=False, sandbox_only=False,
        main_account_eligible=True,
        description="Standard trend-following swing; the default."),
    "aggressive_swing": SwingProfile(
        name="Aggressive Swing",
        risk_per_trade_low=0.010, risk_per_trade_high=0.015,
        max_position_pct=0.20, max_open_positions=5,
        max_sector_concentration=0.40, max_total_open_risk=0.05,
        max_weekly_loss=0.07, max_daily_loss=0.04, max_drawdown_pause=0.15,
        min_risk_reward=2.0, min_avg_dollar_volume=2e6,
        allow_shorts=True, allow_options=False, allow_earnings_trades=False,
        allow_speculative_smallcaps=True, sandbox_only=False,
        main_account_eligible=True,
        description="Higher risk/trade, shorts + small-caps permitted."),
    "high_upside_momentum": SwingProfile(
        name="High-Upside Momentum",
        risk_per_trade_low=0.010, risk_per_trade_high=0.020,
        max_position_pct=0.25, max_open_positions=6,
        max_sector_concentration=0.45, max_total_open_risk=0.06,
        max_weekly_loss=0.08, max_daily_loss=0.05, max_drawdown_pause=0.20,
        min_risk_reward=2.0, min_avg_dollar_volume=1e6,
        allow_shorts=True, allow_options=False, allow_earnings_trades=True,
        allow_speculative_smallcaps=True, sandbox_only=False,
        main_account_eligible=True,
        description="Max upside on HIGH-CONVICTION setups only; up to 2%/trade. "
                    "Earnings trades allowed but flagged high-risk."),
    "speculative_sandbox": SwingProfile(
        # Tuned for a small account. These numbers are meant to be read against the
        # SATELLITE sleeve (sandbox_core.satellite_bankroll(), ~20% of total
        # account equity via the 80/20 core/satellite split), NOT the whole
        # account -- that's what keeps risk_per_trade_high=4% meaningfully
        # aggressive on high-conviction (score>=85) setups without being able
        # to blow up the account: the core VOO sleeve is the hard safety net,
        # this profile governs how hard the satellite is allowed to swing.
        # Position/sector/drawdown caps are real now (the old 100%/100%/60%
        # numbers never actually bound anything at $20 and would be reckless
        # at real-money scale) -- circuit breakers that never trip aren't risk
        # management, they're a placebo.
        name="Speculative Sandbox",
        risk_per_trade_low=0.01, risk_per_trade_high=0.04,
        max_position_pct=0.40, max_open_positions=5,
        max_sector_concentration=0.50, max_total_open_risk=0.15,
        max_weekly_loss=0.15, max_daily_loss=0.08, max_drawdown_pause=0.25,
        min_risk_reward=2.0, min_avg_dollar_volume=1e6,
        allow_shorts=False, allow_options=False, allow_earnings_trades=True,
        allow_speculative_smallcaps=True, sandbox_only=True,
        main_account_eligible=False,
        description="ISOLATED real-money sandbox (RH_SANDBOX_ACCOUNT), sized against "
                    "the 20% active satellite sleeve, not total equity. "
                    "Conviction-scaled risk/trade (1-4%, see trade_proposal."
                    "_risk_fraction); real sector/drawdown/open-risk caps. "
                    "Never affects main accounts. Human approval per trade."),
}

ACTIVE_SWING_PROFILE = "balanced_swing"

SWING_LADDER = ["conservative_swing", "balanced_swing",
                "aggressive_swing", "high_upside_momentum"]

# Default swing watchlist — ~160 liquid momentum names across all major
# sectors + index ETFs for benchmark/bias use.  Expanded from the original
# 75-name list to give the scanner enough cross-sector breadth to surface
# momentum leaders that aren't in the same cluster (e.g., five semis at once).
DEFAULT_WATCHLIST = [
    # --- Index ETFs (benchmarks only — not trade candidates) ---
    "SPY", "QQQ", "IWM",

    # --- Semis & AI hardware (~21) ---
    "NVDA", "AMD", "AVGO", "MU", "QCOM", "AMAT", "LRCX", "KLAC", "MRVL",
    "ARM", "TSM", "ASML", "ON", "SMCI",
    "MPWR", "MCHP", "TER", "ENTG", "ADI", "NXPI", "CDNS",

    # --- Mega-cap tech (~7) ---
    "MSFT", "AAPL", "META", "AMZN", "GOOGL", "TSLA", "NFLX",

    # --- AI / cloud software (~10) ---
    "CRM", "NOW", "ORCL", "ADBE", "INTU", "WDAY",
    "HUBS", "MDB", "VEEV", "SNPS",

    # --- Cybersecurity (~8) ---
    "CRWD", "PANW", "ZS", "NET", "FTNT", "OKTA", "CYBR", "S",

    # --- High-beta / momentum / crypto-adjacent (~12) ---
    "PLTR", "APP", "TTD", "SNOW", "DDOG",
    "MSTR", "COIN", "HOOD", "SOFI", "UPST", "AFRM", "IONQ",

    # --- Consumer / platform / travel (~15) ---
    "UBER", "ABNB", "DASH", "SHOP", "MELI", "SPOT", "ROKU", "PINS",
    "BKNG", "SE", "PDD", "NKE", "ONON", "DKNG", "LYFT",

    # --- Biotech / healthcare (~16) ---
    "LLY", "NVO", "MRNA", "REGN", "ISRG", "HIMS",
    "VRTX", "ABBV", "AMGN", "GILD", "UNH", "DXCM", "NTRA",
    "TMO", "DHR", "IDXX",

    # --- Financials / exchanges (~14) ---
    "JPM", "GS", "V", "MA", "PYPL", "SQ",
    "MS", "BAC", "AXP", "COF", "SCHW", "BX", "MSCI", "SPGI",

    # --- Energy (~10) ---
    "XOM", "CVX", "OXY", "COP", "EOG", "FANG", "LNG", "HAL", "SLB", "DVN",

    # --- Defense / aerospace (~9) ---
    "LMT", "NOC", "AXON", "RKLB", "RTX", "GD", "GE", "TDG", "HEICO",

    # --- Industrials / infrastructure (~10) ---
    "CAT", "DE", "URI", "PWR", "HON", "ETN", "CARR", "ODFL", "FAST", "FDX",

    # --- Materials / mining (~5) ---
    "FCX", "NEM", "MP", "AA", "ALB",

    # --- Digital infrastructure / REITs (~4) ---
    "EQIX", "AMT", "DLR", "PLD",

    # --- Consumer momentum / brands (~9) ---
    "LULU", "CELH", "CAVA", "DUOL", "COST", "MNST", "ELF", "WING", "RCL",

    # --- Gaming / media / entertainment (~4) ---
    "DIS", "TTWO", "EA", "RBLX",

    # --- EV / future mobility (~4) ---
    "RIVN", "NIO", "ACHR", "JOBY",
]

# Individual stocks only (no ETFs) — used by the swing scanner when ETFs
# are not wanted as trade candidates.
_ETF_EXCLUDE = {"SPY", "QQQ", "IWM", "SMH",
                "XLE", "XLF", "XLK", "XLV", "XLI", "XLY", "XLB", "XLRE"}
STOCK_WATCHLIST = [t for t in DEFAULT_WATCHLIST if t not in _ETF_EXCLUDE]

# Holding-period framing (trading days).
HORIZONS = {
    "short_swing": (2, 10),
    "standard_swing": (5, 30),
    "extended_momentum": (30, 63),   # up to ~3 months only if trend holds
}

# Sector groups for diversity-aware scan ranking. Deliberately coarser than
# SECTOR_FOR (which maps to RS-benchmark ETFs): e.g. cyber and software are
# separate groups here even though both benchmark vs XLK.  Tickers not listed
# default to "other" in the scanner.
def _sg(*tickers: str, g: str) -> dict[str, str]:
    return {t: g for t in tickers}

SECTOR_GROUP: dict[str, str] = {
    **_sg("NVDA", "AMD", "AVGO", "MU", "QCOM", "AMAT", "LRCX", "KLAC", "MRVL",
          "ARM", "TSM", "ASML", "ON", "SMCI", "MPWR", "MCHP", "TER", "ENTG",
          "ADI", "NXPI", "CDNS",                                      g="semis"),
    **_sg("MSFT", "AAPL", "META", "AMZN", "GOOGL", "TSLA", "NFLX",  g="tech"),
    **_sg("CRM", "NOW", "ORCL", "ADBE", "INTU", "WDAY",
          "HUBS", "MDB", "VEEV", "SNPS",                               g="software"),
    **_sg("CRWD", "PANW", "ZS", "NET", "FTNT", "OKTA", "CYBR", "S",  g="cyber"),
    **_sg("PLTR", "APP", "TTD", "SNOW", "DDOG",
          "MSTR", "COIN", "HOOD", "SOFI", "UPST", "AFRM", "IONQ",    g="fintech"),
    **_sg("UBER", "ABNB", "DASH", "SHOP", "MELI", "SPOT", "ROKU",
          "PINS", "BKNG", "SE", "PDD", "NKE", "ONON", "DKNG", "LYFT", g="consumer"),
    **_sg("LLY", "NVO", "MRNA", "REGN", "ISRG", "HIMS", "VRTX",
          "ABBV", "AMGN", "GILD", "UNH", "DXCM", "NTRA", "TMO",
          "DHR", "IDXX",                                               g="health"),
    **_sg("JPM", "GS", "V", "MA", "PYPL", "SQ", "MS", "BAC",
          "AXP", "COF", "SCHW", "BX", "MSCI", "SPGI",                g="financials"),
    **_sg("XOM", "CVX", "OXY", "COP", "EOG", "FANG", "LNG",
          "HAL", "SLB", "DVN",                                        g="energy"),
    **_sg("LMT", "NOC", "AXON", "RKLB", "RTX", "GD",
          "GE", "TDG", "HEICO",                                       g="defense"),
    **_sg("CAT", "DE", "URI", "PWR", "HON", "ETN",
          "CARR", "ODFL", "FAST", "FDX",                              g="industrial"),
    **_sg("FCX", "NEM", "MP", "AA", "ALB",                           g="materials"),
    **_sg("EQIX", "AMT", "DLR", "PLD",                               g="infra"),
    **_sg("LULU", "CELH", "CAVA", "DUOL", "COST",
          "MNST", "ELF", "WING", "RCL",                               g="brands"),
    **_sg("DIS", "TTWO", "EA", "RBLX",                               g="media"),
    **_sg("RIVN", "NIO", "ACHR", "JOBY",                             g="ev"),
}


def get_active_swing_profile() -> SwingProfile:
    return SWING_PROFILES[ACTIVE_SWING_PROFILE]


def validate_swing_profiles() -> list[str]:
    problems: list[str] = []
    for key, p in SWING_PROFILES.items():
        if p.risk_per_trade_low > p.risk_per_trade_high:
            problems.append(f"[{key}] risk_per_trade low>high")
        if p.min_risk_reward < 1.0:
            problems.append(f"[{key}] min_risk_reward < 1.0")
        if not p.main_account_eligible and key != "speculative_sandbox":
            problems.append(f"[{key}] main-ineligible but not the sandbox")
        if p.sandbox_only and p.main_account_eligible:
            problems.append(f"[{key}] sandbox_only but main_account_eligible")
    # Monotonic risk ladder (sandbox excluded).
    for a, b in zip(SWING_LADDER, SWING_LADDER[1:]):
        pa, pb = SWING_PROFILES[a], SWING_PROFILES[b]
        if pb.risk_per_trade_high < pa.risk_per_trade_high:
            problems.append(f"ladder: {b} risk/trade < {a}")
        if pb.max_position_pct < pa.max_position_pct:
            problems.append(f"ladder: {b} max position < {a}")
        if pb.max_drawdown_pause < pa.max_drawdown_pause:
            problems.append(f"ladder: {b} drawdown-pause tolerance < {a}")
    sb = SWING_PROFILES["speculative_sandbox"]
    if sb.main_account_eligible:
        problems.append("sandbox must not be main_account_eligible")
    return problems


if __name__ == "__main__":
    issues = validate_swing_profiles()
    print("swing_config: OK" if not issues else "PROBLEMS:\n" + "\n".join(issues))
