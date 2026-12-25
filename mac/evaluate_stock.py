"""
evaluate_stock.py — the full-stack, multi-lens, HONEST evaluation of one ticker.

Runs EVERY method the terminal has and synthesizes them into one picture, with
conflicting signals surfaced (never reduced to a single buy/sell number):

  1. Regime gate            market_bias
  2. Fundamentals/quality   valuation
  3. Valuation risk         dcf (forward + reverse DCF -> chase-risk / size cap)
  4. Revision/SUE/PEAD      earnings_revision_engine   (current-snapshot, flagged)
  5. Insider buying         insider_signal             (SEC Form 4)
  6. Swing setup + risk     swing_scanner + trade_proposal (defined-risk entry)
  7. Fit vs book            open_risk (via trade_proposal gates)
  +  Business profile       business_profile classifies the company (clinical
                            biotech / pharma / bank / insurer / REIT / general);
                            analyses invalid for it are switched off (e.g. no
                            FCF DCF for a bank) and sector_lenses runs only the
                            lenses that apply (R&D pipeline, book value vs ROE,
                            REIT FFO, software Rule of 40, semiconductor cycle).

Standing caveats are always printed: NO validated technical-entry alpha exists;
revisions are snapshot-only; insider is a research lead, not proof; DCF is
valuation-risk context, not a target price. This is decision support for
discipline + sizing + avoiding bad trades — not a market-beating signal.

Usage: python3 evaluate_stock.py TICKER [BANKROLL] [PROFILE]
"""

from __future__ import annotations

import sys


def _safe(fn, default=None):
    try:
        return fn()
    except Exception as e:                       # one lens failing must not kill the report
        return ("__error__", repr(e)[:120]) if default is None else default


def evaluate(ticker: str, bankroll: float | None = None, profile_key: str | None = None):
    ticker = ticker.upper()
    import swing_scanner as sc
    import valuation as val
    import dcf
    import earnings_revision_engine as ere
    import insider_signal as ins
    import trade_proposal as tp
    import swing_config as scfg

    out = {"ticker": ticker, "sections": [], "synth": {}}
    add = lambda s: out["sections"].append(s)

    # 1+6) scan gives BOTH market bias and the swing candidate in one call
    scan_res = _safe(lambda: sc.scan(watchlist=[ticker], with_catalysts=1))
    bias = cand = None
    if isinstance(scan_res, tuple) and len(scan_res) == 2 and not (
            isinstance(scan_res[0], str) and scan_res[0] == "__error__"):
        cands, bias = scan_res
        cand = cands[0] if cands else None

    # regime
    if bias is not None:
        import market_bias as mb
        add(mb.format_bias(bias))
        out["synth"]["regime"] = getattr(bias, "bias", "?")
    else:
        add("  REGIME: unavailable (scan/data failed).")

    # 2) fundamentals (reused downstream)
    f = _safe(lambda: val.fetch_fundamentals(ticker, realtime=True))
    if f is not None and not (isinstance(f, tuple) and f and f[0] == "__error__"):
        add(val.format_fundamentals(f))
    else:
        f = None
        add("  FUNDAMENTALS: unavailable.")

    # 2b) what kind of business is this? decides which analyses are valid
    import business_profile as bpm
    prof = _safe(lambda: bpm.fetch_profile(ticker))
    if not isinstance(prof, bpm.BusinessProfile):
        prof = None
        add("  BUSINESS PROFILE: unavailable — running the general stack.")
    else:
        add(bpm.format_profile(prof))
        out["synth"]["archetype"] = prof.archetype

    # 3) valuation risk (forward + reverse DCF) — only where an FCF DCF is valid
    if prof is not None and prof.suppresses("fcf_dcf"):
        add(f"  VALUATION RISK (FCF DCF): skipped — {prof.suppressed['fcf_dcf']}.")
    elif f is not None:
        vr = _safe(lambda: dcf.valuation_risk_report(f))
        if isinstance(vr, dict):
            add(dcf.format_valuation_risk(vr))
            out["synth"]["valuation_risk"] = vr["risk_level"]
            out["synth"]["size_cap"] = vr["size_cap"]

    # 3b) sector lenses that apply to this archetype (and only those)
    if prof is not None:
        import sector_lenses as sl
        lens = _safe(lambda: sl.run_lenses(prof))
        if isinstance(lens, dict):
            if lens["lines"]:
                add("\n".join(lens["lines"]))
            out["synth"].update(lens["synth"])

    # 4) revisions / SUE / PEAD
    rev = _safe(lambda: ere.analyze(ticker, f=f))
    if rev is not None and not (isinstance(rev, tuple) and rev and rev[0] == "__error__"):
        add(ere.format_signal(rev))
        out["synth"]["revision_score"] = rev.revision_score
        out["synth"]["pead"] = rev.pead_candidate

    # 5) insider
    insig = _safe(lambda: ins.analyze(ticker, lookback_days=120, cap=40))
    if insig is not None and not (isinstance(insig, tuple) and insig and insig[0] == "__error__"):
        add(ins.format_signal(insig))
        out["synth"]["insider_score"] = insig.score
        out["synth"]["insider_cluster"] = insig.cluster

    # 6) swing setup + defined-risk proposal (with live risk gates)
    if cand is not None and bias is not None:
        bk = bankroll if bankroll is not None else tp.live_bankroll()
        profile = scfg.SWING_PROFILES.get(profile_key) if profile_key else None
        prop = _safe(lambda: _proposal(tp, cand, bk, profile, bias))
        if isinstance(prop, str):
            add(prop)
        out["synth"]["swing_score"] = getattr(cand, "score", None)
    else:
        add("  SWING SETUP: no clean candidate (insufficient data or filtered out).")

    out["verdict"] = _synthesize(out["synth"])
    return out


def _proposal(tp, cand, bankroll, profile, bias):
    ors, cs = tp.assemble_gates(bankroll, profile, bias.bias)
    p = tp.build_proposal(cand, bankroll=bankroll, profile=profile,
                          market_bias_label=bias.bias, open_risk_state=ors,
                          circuit_state=cs)
    return tp.format_proposal(p) + f"\n  [verdict={getattr(p, 'verdict', '?')}]"


def _synthesize(s: dict) -> str:
    """Honest hierarchy verdict — surfaces tension, never a single buy/sell."""
    regime = s.get("regime", "?")
    vr = s.get("valuation_risk")
    ins_score = s.get("insider_score", 0) or 0
    rev_score = s.get("revision_score", 0) or 0
    swing = s.get("swing_score")
    pead = s.get("pead")
    alpha_support = (ins_score >= 55) or (rev_score >= 70) or (pead == "yes")

    lines = []
    if regime in ("bearish", "choppy"):
        lines.append(f"REGIME RISK-OFF ({regime}) — bias is to NOT initiate new longs.")
    if vr == "extreme":
        lines.append("VALUATION RISK EXTREME — chase risk high; cap size hard, do not chase.")
    elif vr == "high":
        lines.append("Valuation rich — size down; this is not a value entry.")
    arche = s.get("archetype")
    if arche and arche != "general":
        bits = [f"profile {arche}"]
        if s.get("pipeline_programs"):
            bits.append(f"{s['pipeline_programs']} programs, "
                        f"{s.get('pipeline_expected_approvals', 0):.1f} expected approvals, "
                        f"P(>=1) {s.get('pipeline_p_any', 0):.0%} correlated")
        if s.get("book_value_read"):
            bits.append(s["book_value_read"])
        if s.get("p_ffo"):
            bits.append(f"P/FFO {s['p_ffo']}x")
        if s.get("rule40") is not None:
            r = f"Rule of 40: {s['rule40']}"
            if s.get("rule40_after_sbc") is not None:
                r += f" ({s['rule40_after_sbc']} after stock pay)"
            bits.append(r)
        if s.get("semi_late_cycle_flags") is not None:
            n = s["semi_late_cycle_flags"]
            bits.append("no late-cycle flags" if n == 0 else
                        f"{n} late-cycle flag{'s' if n > 1 else ''}")
        lines.append("Sector lens: " + "; ".join(bits) + "  (context, not alpha).")
    if alpha_support:
        bits = []
        if ins_score >= 55:
            bits.append(f"insider buying ({ins_score:.0f})")
        if rev_score >= 70:
            bits.append(f"strong EPS revisions ({rev_score:.0f})")
        if pead == "yes":
            bits.append("active PEAD window")
        lines.append("Alpha-CONTEXT support: " + ", ".join(bits)
                     + "  (lead, NOT validated alpha).")
    else:
        lines.append("No meaningful alpha-context support (insider/revisions weak).")
    if swing is not None:
        if swing >= 75:
            lines.append(f"Swing setup strong ({swing:.0f}) — but the score has NO "
                         "validated entry alpha; treat as timing/structure only.")
        elif swing >= 65:
            lines.append(f"Swing setup ok ({swing:.0f}); entry-alpha unproven.")
        else:
            lines.append(f"Swing setup weak ({swing:.0f}) — no clean entry now.")
    # headline
    if regime in ("bearish", "choppy"):
        head = "NO-TRADE / risk-off regime"
    elif swing is not None and swing >= 65 and alpha_support and vr not in ("extreme",):
        head = "WATCH-TO-TRADE: setup + alpha-context align (size for valuation risk)"
    elif swing is not None and swing >= 65 and not alpha_support:
        head = "CLEAN SETUP, WEAK ALPHA SUPPORT — technical-only, no proven edge"
    elif alpha_support and (swing is None or swing < 65):
        head = "ALPHA-CONTEXT but no clean entry — watchlist, wait for setup"
    elif vr == "extreme":
        head = "GOOD COMPANY maybe, BUT valuation chase-risk extreme"
    else:
        head = "NO-TRADE — nothing aligns"
    return head + "\n    " + "\n    ".join(lines)


def format_report(out: dict) -> str:
    L = ["=" * 74, f"  FULL EVALUATION — {out['ticker']}", "=" * 74]
    for sec in out["sections"]:
        L.append(sec); L.append("")
    L.append("-" * 74)
    L.append(f"  VERDICT: {out['verdict']}")
    L.append("-" * 74)
    L.append("  ⚠ Decision support only. NO validated technical-entry alpha exists in "
             "this system (proven OOS). Revisions are current-snapshot; insider is a "
             "research lead, not proof; DCF is valuation-risk context, not a target "
             "price. Human approval required; no autonomous execution.")
    return "\n".join(L)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("Usage: python3 evaluate_stock.py TICKER [BANKROLL] [PROFILE]")
        return 1
    tk = args[0]
    bk = float(args[1]) if len(args) > 1 else None
    pk = args[2] if len(args) > 2 else None
    print(format_report(evaluate(tk, bk, pk)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
