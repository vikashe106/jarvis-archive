"""
Config audit: validates the canonical config AND checks the Streamlit
dashboard's user_settings.json for drift against it.

Run:  python3 config_audit.py            # report only
      python3 config_audit.py --fix      # reconcile dashboard JSON to canonical

Never silently diverges: --fix only touches the known hard-constraint fields
(target weights, single-position cap, risk profile label) and leaves
preferences (e.g. weekly_contribution) as warnings for the human to decide.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import investing_config as cfg

DASH_SETTINGS = Path.home() / "weekly-investing-dashboard" / "config" / "user_settings.json"


def _weights_match(a: dict, b: dict, tol: float = 1e-6) -> bool:
    if set(a) != set(b):
        return False
    return all(abs(a[k] - b[k]) <= tol for k in a)


def audit(fix: bool = False) -> int:
    problems = cfg.validate_config()
    warnings: list[str] = []

    print("=" * 64)
    print("  CONFIG AUDIT")
    print("=" * 64)

    print("\n[1] Canonical config (investing_config.py)")
    if problems:
        for p in problems:
            print("  ERROR:", p)
    else:
        print("  OK — internally consistent.")

    ap = cfg.get_active_profile()
    print(f"\n[1b] Active risk profile: {ap.name}  ({cfg.ACTIVE_PROFILE})")
    print(f"     vol band {ap.target_vol_low:.0%}-{ap.target_vol_high:.0%} | "
          f"stock cap {ap.max_stock_weight:.0%} | ETF cap {ap.max_etf_weight:.0%} | "
          f"spec sleeve {ap.max_speculative_weight:.0%}")
    print(f"     cash {ap.cash_floor:.0%}-{ap.cash_ceiling:.0%} | "
          f"drawdown warn {ap.max_drawdown_warn:.0%} | "
          f"regime dev {ap.max_regime_deviation_pp:.0%} | "
          f"taxable-selling {'yes' if ap.allow_taxable_selling else 'new-cash-first'}")

    print(f"\n[2] Dashboard settings ({DASH_SETTINGS.name})")
    if not DASH_SETTINGS.exists():
        print("  MISSING — dashboard not installed at expected path; skipping.")
        return 1 if problems else 0

    settings = json.loads(DASH_SETTINGS.read_text())
    changed = False

    # 2a. Taxable target weights
    dash_tax = settings.get("target_weights_robinhood", {})
    if not _weights_match(dash_tax, cfg.TAXABLE.targets):
        print(f"  DRIFT: taxable weights differ from canonical")
        print(f"         dashboard:  {dash_tax}")
        print(f"         canonical:  {cfg.TAXABLE.targets}")
        if fix:
            settings["target_weights_robinhood"] = dict(cfg.TAXABLE.targets)
            changed = True
    else:
        print("  OK: taxable weights match canonical.")

    # 2b. Roth target weights
    dash_roth = settings.get("target_weights_roth", {})
    if not _weights_match(dash_roth, cfg.ROTH.targets):
        print(f"  DRIFT: Roth weights differ from canonical")
        print(f"         dashboard:  {dash_roth}")
        print(f"         canonical:  {cfg.ROTH.targets}")
        if fix:
            settings["target_weights_roth"] = dict(cfg.ROTH.targets)
            changed = True
    else:
        print("  OK: Roth weights match canonical.")

    # 2c. Single-position cap vs stated 25% constraint
    cap = settings.get("max_single_stock_pct")
    if cap is not None and cap > cfg.MAX_WEIGHT + 1e-9:
        print(f"  DRIFT: max_single_stock_pct {cap:.0%} exceeds hard cap "
              f"{cfg.MAX_WEIGHT:.0%} (profile='{settings.get('risk_profile')}')")
        if fix:
            settings["max_single_stock_pct"] = cfg.MAX_WEIGHT
            if settings.get("risk_profile") == "aggressive":
                settings["risk_profile"] = "moderate"
            changed = True
    else:
        print("  OK: single-position cap within hard constraint.")

    # 2c2. Dashboard risk_profile label should map to a canonical profile key.
    _alias = {"moderate": "balanced"}
    dash_prof = settings.get("risk_profile")
    norm = _alias.get(dash_prof, dash_prof)
    if norm not in cfg.PROFILES:
        print(f"  DRIFT: dashboard risk_profile '{dash_prof}' is not a canonical "
              f"profile {list(cfg.PROFILES)}")
        if fix:
            settings["risk_profile"] = cfg.ACTIVE_PROFILE
            changed = True
    elif norm != dash_prof:
        print(f"  NOTE: dashboard risk_profile '{dash_prof}' -> canonical '{norm}'")
        if fix:
            settings["risk_profile"] = norm
            changed = True
    else:
        print(f"  OK: dashboard risk_profile '{dash_prof}' is canonical.")

    # 2d. Soft preferences -> warnings only (human decides)
    wk = settings.get("weekly_contribution")
    if wk is not None and abs(wk - 289.0) > 25:
        warnings.append(
            f"weekly_contribution={wk} differs from budget-implied ~289 "
            f"(example). Preference, not enforced.")

    if warnings:
        print("\n[3] Warnings (human decision, not auto-fixed)")
        for w in warnings:
            print("  -", w)

    if fix and changed:
        DASH_SETTINGS.write_text(json.dumps(settings, indent=2))
        print(f"\n  -> Reconciled dashboard JSON written to {DASH_SETTINGS}")
    elif fix:
        print("\n  -> Nothing to fix; dashboard already matches canonical.")

    return 1 if problems else 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fix", action="store_true",
                   help="Reconcile dashboard hard-constraint fields to canonical")
    args = p.parse_args()
    return audit(fix=args.fix)


if __name__ == "__main__":
    sys.exit(main())
