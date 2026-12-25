"""
Configuration for the full-universe discovery scan (universe.py /
universe_screen.py / run_universe_scan.py). Every threshold and weight the
discovery funnel uses lives here — documented, no magic numbers buried in code.

The funnel order is deliberate and set by the honest ledger: technicals RANK
setups but do not establish return edge, so allocation conviction comes from
the fundamental pre-screen (quality/valuation/revisions). The setup score is
the ENTRY lens / tiebreaker, applied only to the pre-screen's top names —
never the primary ranking.
"""

from __future__ import annotations

from pathlib import Path

# --- Files (data/ dir, per the discovery-scan spec; distinct from the ~/.
#     hidden caches the focused scanner uses) ---
DATA_DIR = Path.home() / "data"
UNIVERSE_FILE = DATA_DIR / "universe.json"
SCAN_CACHE_FILE = DATA_DIR / "universe_scan_cache.json"

# --- Universe freshness ---
UNIVERSE_MAX_AGE_DAYS = 100        # warn LOUDLY past this; never silently use older
SCAN_STALE_HOURS = 24.0            # scan_universe labels older results STALE (matches portfolio_review)

# --- Hard build-time liquidity filters ---
MIN_PRICE = 5.0                    # exclude sub-$5
MIN_ADV_USD = 10_000_000.0         # 20-day average daily DOLLAR volume floor
ADV_LOOKBACK_DAYS = 20
MIN_MARKET_CAP = 300_000_000.0     # exclude micro-caps (near-guaranteed by S&P 1500 membership;
                                   # applied at the fundamental step where market cap is known)

# --- Batch / rate-limit controls (yfinance .info is free but Yahoo throttles
#     sustained bulk; these keep a full ~1,100-1,300-name nightly run reliable) ---
OHLCV_CHUNK = 120                  # batched price download chunk (reuses swing_scanner._download_frames)
FUNDAMENTAL_SLEEP_S = 0.4          # pause between per-name .info fetches
FUNDAMENTAL_CHUNK = 50             # names per progress/checkpoint block
MAX_RETRIES_PER_NAME = 1           # one retry max per failed name per run
DRY_RUN_SAMPLE = 25                # names scanned in --dry-run to extrapolate a full-run estimate

# --- Setup-score stage: only the pre-screen's top N get the (cheaper) setup score ---
SETUP_SCORE_TOP_N = 100

# --- Fundamental pre-screen composite weights (must sum to 1.0). The pre-screen
#     rank blends valuation, revision breadth, and quality — the three things the
#     ledger says drive conviction. Revision momentum is a NEAR-MISS context
#     signal (not adopted alpha) — it is an input here, never claimed as edge. ---
PRESCREEN_WEIGHTS = {
    "valuation": 0.40,     # cheap vs growth (PEG, or fwd P/E normalized by growth)
    "revisions": 0.30,     # net analyst EPS-revision breadth (up vs down, last 30d)
    "quality":   0.30,     # FCF-positive + net-cash + ROE flags
}

# Quality-flag thresholds (documented; each contributes to the 0-1 quality sub-score)
QUALITY_ROE_GOOD = 0.15            # ROE at/above this = quality point
QUALITY_MIN_INPUTS = 2             # a name needs >= this many present quality inputs to be scored

# A name must have valuation AND revision inputs present to be RANKABLE; otherwise
# it is reported "unrankable" with the reason (no silently-computed score).
PRESCREEN_REQUIRED = ("valuation", "revisions")


def validate_config() -> list[str]:
    problems = []
    s = sum(PRESCREEN_WEIGHTS.values())
    if abs(s - 1.0) > 1e-9:
        problems.append(f"PRESCREEN_WEIGHTS sum to {s}, not 1.0")
    if MIN_PRICE <= 0 or MIN_ADV_USD <= 0:
        problems.append("liquidity floors must be positive")
    return problems


if __name__ == "__main__":
    issues = validate_config()
    print("scanner_config: OK" if not issues else "PROBLEMS:\n" + "\n".join(issues))
