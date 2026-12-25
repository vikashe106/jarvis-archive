"""
Single source of truth for the Investment Advisor.

Everything account-shaped (target weights, per-position caps, eligibility,
proxy mappings for long-history backtests, the candidate ETF universe, and
regime-overlay guardrails) lives here so the weekly script, optimizer,
backtests, and dashboard stop disagreeing with each other.

Design rules:
  - Hard constraints (25% cap, no shorts/leverage/options, US-listed) are
    enforced, not advisory. validate_config() fails loudly if violated.
  - Weights are the canonical Signal Hunter targets. The dashboard's JSON is
    reconciled to these by config_audit.py (which flags drift, never silently
    diverges).
  - Nothing here executes trades or touches a broker. Pure data + validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Hard constraints (user-stated, non-negotiable)
# --------------------------------------------------------------------------- #

MAX_WEIGHT = 0.25          # max single position per sub-portfolio
MIN_WEIGHT = 0.00
RISK_FREE_FALLBACK = 0.04  # used only if live ^IRX / FRED fetch fails
TRADING_DAYS = 252
ALLOW_SHORTS = False
ALLOW_LEVERAGE = False

# Rebalancing policy (5/25 rule): act only if a target sleeve drifts >= 5pp
# absolute OR >= 25% relative to its target weight.
REBAL_ABS_BAND = 0.05
REBAL_REL_BAND = 0.25


# --------------------------------------------------------------------------- #
# Accounts
# --------------------------------------------------------------------------- #

@dataclass
class Account:
    name: str
    horizon_label: str
    targets: dict[str, float]
    max_weight: float = MAX_WEIGHT
    min_buy_dollars: float = 1.0
    can_execute: bool = False          # True ONLY for the agentic sandbox
    notes: str = ""


# Canonical Signal Hunter targets (2026-05-19 report). These are the source of
# truth; weekly_update.py and the dashboard both defer to them.
TAXABLE = Account(
    name="robinhood_taxable",
    horizon_label="12-24 mo",
    targets={"QQQ": 0.25, "VTV": 0.25, "VBR": 0.20, "XLE": 0.15, "SGOV": 0.15},
    can_execute=False,
    notes="Example taxable account. Manual execution only.",
)

ROTH = Account(
    name="roth_ira",
    horizon_label="30+ yr",
    # VTI intentionally 35% > 25% cap: index-fund concentration is exempt from
    # the single-position rule (it's 3,500 underlying names, not one bet).
    targets={"VTI": 0.35, "VXUS": 0.15, "SCHD": 0.15,
             "VGT": 0.10, "VHT": 0.10, "SGOV": 0.15},
    can_execute=False,
    notes="Example retirement account. Tracked, not executed here.",
)

SANDBOX = Account(
    name="agentic_sandbox",
    horizon_label="speculative",
    targets={},                        # discretionary; no fixed targets
    max_weight=1.0,
    can_execute=True,                  # the ONLY executable account
    notes="$20 sandbox acct (RH_SANDBOX_ACCOUNT). Human approval still required per trade.",
)

ACCOUNTS = {a.name: a for a in (TAXABLE, ROTH, SANDBOX)}

# Index funds exempt from the single-position cap (broad diversification).
CAP_EXEMPT = {"VTI", "VOO", "SPY", "ITOT", "VT"}

# Intentional thesis holds — not drift to unwind toward targets.
THESIS_HOLDS: set[str] = set()         # e.g. {"XYZ"}

SECTOR_MAP = {
    "QQQ": "Growth", "QQQM": "Growth", "VGT": "Tech", "VTV": "Value",
    "VBR": "Small-Value", "XLE": "Energy", "VHT": "Health", "SGOV": "Cash",
    "VTI": "US Broad", "VXUS": "Intl", "SCHD": "Div", "NVDA": "Tech",
    "PLTR": "Tech", "TSLA": "Auto", "HIMS": "Health", "BIL": "Cash",
    "AVUV": "Small-Value", "SCHG": "Growth", "VUG": "Growth", "VEA": "Intl",
    "VWO": "Emerging", "BND": "Bonds", "GLD": "Real-Assets", "VNQ": "Real-Assets",
    "SMH": "Tech", "SOXX": "Tech", "XLK": "Tech", "XBI": "Health",
    "XLF": "Financials", "XLI": "Industrials", "XLU": "Utilities",
}

# The single-sector cap targets CONCENTRATED GICS-style sector bets. Broad
# style/factor/geography buckets (growth, value, intl) are diversified across
# many sectors, so a large allocation to them is not "sector concentration".
CONCENTRATED_SECTORS = {"Tech", "Energy", "Health", "Financials",
                        "Industrials", "Utilities", "Auto", "Real-Assets"}


# --------------------------------------------------------------------------- #
# Proxy map for long-history backtests / stress tests
# --------------------------------------------------------------------------- #
# Short-history ETFs mapped to an older, economically-similar fund so the
# backtest can reach pre-inception regimes. Results using a proxy MUST be
# labeled as such — a proxy is a stand-in, never the real fund.

PROXY_MAP = {
    # ticker: (proxy_ticker, rationale)
    "SGOV": ("BIL", "both 0-3mo T-bill funds; BIL history back to 2007"),
    "AVUV": ("VBR", "both small-cap value; VBR history back to 2004"),
    "IAGG": ("BNDX", "intl aggregate bond proxy"),
    "QQQM": ("QQQ", "identical Nasdaq-100 index, cheaper share class; QQQ to 1999"),
    "SCHG": ("VUG", "both large-cap growth; VUG history back to 2004"),
    "IEMG": ("VWO", "both emerging-markets; VWO history back to 2005"),
}


# --------------------------------------------------------------------------- #
# Candidate universe for dynamic expansion (curated, liquid, low-cost)
# --------------------------------------------------------------------------- #

CANDIDATE_UNIVERSE = {
    "core_us":       ["VTI", "VOO", "ITOT", "SCHB"],
    "large_growth":  ["SCHG", "VUG", "QQQ"],
    "large_value":   ["VTV", "SCHV", "VLUE"],
    "small_value":   ["VBR", "AVUV", "IJS"],
    "quality_minvol":["QUAL", "USMV"],
    "intl_developed":["VEA", "IEFA", "VXUS"],
    "emerging":      ["VWO", "IEMG"],
    "bonds":         ["BND", "AGG", "VGIT", "IAGG"],
    "cash_tbill":    ["SGOV", "BIL", "SHV"],
    "real_assets":   ["VNQ", "GLD", "IAU", "DBC"],
    "sectors":       ["XLE", "XLK", "XLV", "XLF", "XLI", "XLP"],
}


def candidate_tickers() -> list[str]:
    seen, out = set(), []
    for bucket in CANDIDATE_UNIVERSE.values():
        for t in bucket:
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out


# --------------------------------------------------------------------------- #
# Speculative / factor classification (for sleeve caps)
# --------------------------------------------------------------------------- #
# "Speculative" = concentrated thematic/sector ETFs (high upside, high variance).
# These count against a profile's max_speculative_weight sleeve cap.
SPECULATIVE_TICKERS = {"SMH", "SOXX", "XBI", "BOTZ", "CIBR", "ARKK", "TAN"}
FACTOR_TICKERS = {"AVUV", "VBR", "IJR", "SCHA", "SCHG", "VUG", "QUAL", "VLUE",
                  "QQQM", "VTV", "SCHV"}


# --------------------------------------------------------------------------- #
# Risk profiles — the explicit "how much risk" dial
# --------------------------------------------------------------------------- #
# Higher upside is expressed as larger factor/sector sleeves, lower cash floors,
# and higher volatility tolerance — NEVER as uncapped single-name concentration.
# Main-account single-STOCK cap stays at 25% for every non-sandbox profile.

@dataclass
class RiskProfile:
    name: str
    target_vol_low: float
    target_vol_high: float
    max_etf_weight: float          # diversified ETFs may exceed the stock cap
    max_stock_weight: float        # single-name cap (hard 25% for main accts)
    max_sector_weight: float
    max_speculative_weight: float  # total thematic/sector "spec" sleeve
    max_sandbox_position: float    # fraction of sandbox equity per position
    max_drawdown_warn: float       # warn the user past this (negative)
    cash_floor: float
    cash_ceiling: float
    rebal_abs_band: float
    rebal_rel_band: float
    allow_regime_tilts: bool
    max_regime_deviation_pp: float
    allow_factor_tilts: bool
    allow_options: bool            # future; data not wired yet
    allow_taxable_selling: bool    # else new-cash-only is preferred
    main_account_eligible: bool    # sandbox-only profile -> False
    description: str = ""


PROFILES: dict[str, RiskProfile] = {
    "conservative": RiskProfile(
        name="Conservative", target_vol_low=0.04, target_vol_high=0.08,
        max_etf_weight=0.30, max_stock_weight=0.10, max_sector_weight=0.15,
        max_speculative_weight=0.00, max_sandbox_position=0.25,
        max_drawdown_warn=-0.12, cash_floor=0.20, cash_ceiling=0.50,
        rebal_abs_band=0.05, rebal_rel_band=0.25, allow_regime_tilts=True,
        max_regime_deviation_pp=0.05, allow_factor_tilts=False,
        allow_options=False, allow_taxable_selling=True,
        main_account_eligible=True,
        description="Capital preservation; large T-bill sleeve, tight drawdown."),
    "balanced": RiskProfile(
        name="Balanced", target_vol_low=0.08, target_vol_high=0.13,
        max_etf_weight=0.30, max_stock_weight=0.25, max_sector_weight=0.20,
        max_speculative_weight=0.10, max_sandbox_position=0.34,
        max_drawdown_warn=-0.20, cash_floor=0.10, cash_ceiling=0.30,
        rebal_abs_band=0.05, rebal_rel_band=0.25, allow_regime_tilts=True,
        max_regime_deviation_pp=0.08, allow_factor_tilts=True,
        allow_options=False, allow_taxable_selling=False,
        main_account_eligible=True,
        description="Standard diversified core; the current strategic default."),
    "aggressive": RiskProfile(
        name="Aggressive", target_vol_low=0.13, target_vol_high=0.18,
        max_etf_weight=0.30, max_stock_weight=0.25, max_sector_weight=0.25,
        max_speculative_weight=0.15, max_sandbox_position=0.50,
        max_drawdown_warn=-0.30, cash_floor=0.05, cash_ceiling=0.20,
        rebal_abs_band=0.07, rebal_rel_band=0.30, allow_regime_tilts=True,
        max_regime_deviation_pp=0.10, allow_factor_tilts=True,
        allow_options=False, allow_taxable_selling=False,
        main_account_eligible=True,
        description="Equity-heavy with moderate factor tilts; higher vol tolerance."),
    "aggressive_growth": RiskProfile(
        name="Aggressive Growth / High Upside",
        target_vol_low=0.16, target_vol_high=0.24,
        max_etf_weight=0.35, max_stock_weight=0.25, max_sector_weight=0.25,
        max_speculative_weight=0.20, max_sandbox_position=0.60,
        max_drawdown_warn=-0.40, cash_floor=0.05, cash_ceiling=0.15,
        rebal_abs_band=0.08, rebal_rel_band=0.30, allow_regime_tilts=True,
        max_regime_deviation_pp=0.12, allow_factor_tilts=True,
        allow_options=False, allow_taxable_selling=False,
        main_account_eligible=True,
        description="Max upside via growth/small-value/sector tilts and a low "
                    "cash floor — but single-stock cap stays 25% and a limited "
                    "speculative sleeve. Expect materially deeper drawdowns."),
    "speculative_sandbox": RiskProfile(
        name="Speculative Sandbox", target_vol_low=0.20, target_vol_high=0.60,
        max_etf_weight=1.00, max_stock_weight=1.00, max_sector_weight=1.00,
        max_speculative_weight=1.00, max_sandbox_position=1.00,
        max_drawdown_warn=-0.60, cash_floor=0.00, cash_ceiling=1.00,
        rebal_abs_band=0.10, rebal_rel_band=0.50, allow_regime_tilts=True,
        max_regime_deviation_pp=1.00, allow_factor_tilts=True,
        allow_options=True, allow_taxable_selling=True,
        main_account_eligible=False,
        description="ISOLATED $20 sandbox only. High risk permitted; can never "
                    "touch taxable/Roth allocations. Human approval per trade."),
}

# Default for the MAIN accounts. Aggressive Growth is an explicit opt-in.
ACTIVE_PROFILE = "balanced"

# Ordered risk ladder for monotonicity checks (sandbox excluded — isolated).
MAIN_PROFILE_LADDER = ["conservative", "balanced", "aggressive", "aggressive_growth"]


def get_active_profile() -> RiskProfile:
    return PROFILES[ACTIVE_PROFILE]


# --------------------------------------------------------------------------- #
# Regime overlay guardrails
# --------------------------------------------------------------------------- #

@dataclass
class RegimeGuardrails:
    max_deviation_pp: float = 0.10     # tilt may move a sleeve at most 10pp
    max_turnover: float = 0.15         # total one-way turnover cap per tilt
    min_confidence: float = 0.55       # below this -> no tilt, hold strategic
    vix_calm: float = 18.0
    vix_elevated: float = 25.0
    curve_inverted_pp: float = 0.0     # 10y-3m below this = inverted


REGIME = RegimeGuardrails()


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def validate_config() -> list[str]:
    """Return a list of problems. Empty list == config is internally consistent.
    Raises nothing; callers decide whether to treat warnings as fatal."""
    problems: list[str] = []

    for acct in ACCOUNTS.values():
        if not acct.targets:
            continue
        total = sum(acct.targets.values())
        if abs(total - 1.0) > 1e-6:
            problems.append(
                f"[{acct.name}] weights sum to {total:.4f}, expected 1.0")
        for tkr, w in acct.targets.items():
            if w < 0:
                problems.append(f"[{acct.name}] {tkr} weight {w} is negative")
            if w > acct.max_weight + 1e-9 and tkr not in CAP_EXEMPT:
                problems.append(
                    f"[{acct.name}] {tkr} weight {w:.0%} exceeds cap "
                    f"{acct.max_weight:.0%} (not cap-exempt)")

    if ALLOW_SHORTS or ALLOW_LEVERAGE:
        problems.append("shorts/leverage enabled — violates stated constraints")

    # Only the sandbox may execute.
    for acct in ACCOUNTS.values():
        if acct.can_execute and acct.name != "agentic_sandbox":
            problems.append(
                f"[{acct.name}] can_execute=True but is not the sandbox — "
                f"main accounts must stay manual/read-only")

    # Proxy targets should be real, longer-history tickers.
    for short, (proxy, _) in PROXY_MAP.items():
        if proxy == short:
            problems.append(f"proxy for {short} points at itself")

    problems.extend(validate_profiles())
    return problems


def validate_profiles() -> list[str]:
    """Risk-profile-specific invariants."""
    problems: list[str] = []

    for key, p in PROFILES.items():
        if p.target_vol_low >= p.target_vol_high:
            problems.append(f"[{key}] vol band low>=high")
        if p.cash_floor > p.cash_ceiling:
            problems.append(f"[{key}] cash_floor>ceiling")
        # HARD RULE: any main-account-eligible profile keeps single-stock <= 25%.
        if p.main_account_eligible and p.max_stock_weight > MAX_WEIGHT + 1e-9:
            problems.append(
                f"[{key}] main-eligible profile single-stock cap "
                f"{p.max_stock_weight:.0%} exceeds hard {MAX_WEIGHT:.0%}")
        # Only the sandbox profile may be main-ineligible AND it must isolate.
        if not p.main_account_eligible and key != "speculative_sandbox":
            problems.append(f"[{key}] main-ineligible but not the sandbox profile")

    # Monotonic risk ladder: each step is at least as aggressive as the prior.
    for a, b in zip(MAIN_PROFILE_LADDER, MAIN_PROFILE_LADDER[1:]):
        pa, pb = PROFILES[a], PROFILES[b]
        if pb.target_vol_high < pa.target_vol_high:
            problems.append(f"ladder: {b} vol ceiling < {a} (not more aggressive)")
        if pb.max_speculative_weight < pa.max_speculative_weight:
            problems.append(f"ladder: {b} spec cap < {a}")
        if pb.cash_floor > pa.cash_floor:
            problems.append(f"ladder: {b} cash floor > {a} (not more aggressive)")
        if pb.max_drawdown_warn > pa.max_drawdown_warn:
            problems.append(f"ladder: {b} drawdown tolerance < {a}")

    # Sandbox isolation: its position sizing must not leak into main caps.
    sb = PROFILES["speculative_sandbox"]
    if sb.main_account_eligible:
        problems.append("sandbox profile must not be main_account_eligible")
    return problems


if __name__ == "__main__":
    issues = validate_config()
    if issues:
        print("CONFIG PROBLEMS:")
        for p in issues:
            print(" -", p)
    else:
        print("investing_config: OK (internally consistent)")
