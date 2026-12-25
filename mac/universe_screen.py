"""
Fundamental pre-screen ranking — the PURE, network-free core of the discovery
funnel. Takes a list of already-fetched fundamental records and produces a
cross-sectional pre-screen rank, honoring the no-fabrication rule: a name with
missing required inputs is returned "unrankable" WITH a reason, never a silently
computed score.

Ranking philosophy (honest ledger): conviction comes from valuation + revision
breadth + quality, NOT technicals. The setup score is applied later, only to the
top names, as the entry lens. Revision momentum is a context input, not adopted
alpha — it's labeled as such everywhere.

Cross-sectional: components are percentile-ranked WITHIN the scanned batch (so
absolute-value scale differences across metrics don't distort the blend).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import scanner_config as cfg


@dataclass
class PreScreenRow:
    ticker: str
    rankable: bool
    reason: str = ""                       # why unrankable, if so
    prescreen_score: float | None = None   # 0-100 composite (None if unrankable)
    valuation_input: float | None = None   # PEG-equivalent (lower = cheaper)
    revision_net: float | None = None      # (up-down)/(up+down), -1..1
    quality_flags: int | None = None       # count of quality points hit
    # carried-through raw context for the output table:
    fwd_pe: float | None = None
    growth: float | None = None
    eps_up: int | None = None
    eps_down: int | None = None
    market_cap: float | None = None
    sector: str = ""


def _peg_equiv(f: dict) -> float | None:
    """Valuation input: PEG if present, else forward P/E divided by growth%.
    Lower = cheaper relative to growth. None if uncomputable (no fabrication)."""
    peg = f.get("peg")
    if peg is not None and peg > 0:
        return float(peg)
    fpe, g = f.get("forward_pe"), f.get("revenue_growth")
    if fpe and fpe > 0 and g and g > 0:
        return float(fpe) / (float(g) * 100.0)   # g is a fraction -> %
    return None


def _revision_net(f: dict) -> float | None:
    up, dn = f.get("eps_up_30d"), f.get("eps_down_30d")
    if up is None and dn is None:
        return None
    up, dn = int(up or 0), int(dn or 0)
    tot = up + dn
    if tot == 0:
        return 0.0
    return (up - dn) / tot


def _quality(f: dict) -> tuple[int | None, int]:
    """Returns (points_hit, inputs_present). Points: FCF-positive, net-cash,
    ROE>=threshold. None if too few inputs present to judge."""
    points = present = 0
    fcf = f.get("fcf")
    if fcf is not None:
        present += 1
        points += 1 if fcf > 0 else 0
    cash, debt = f.get("total_cash"), f.get("total_debt")
    if cash is not None or debt is not None:
        present += 1
        points += 1 if (float(cash or 0) - float(debt or 0)) > 0 else 0
    roe = f.get("roe")
    if roe is not None:
        present += 1
        points += 1 if roe >= cfg.QUALITY_ROE_GOOD else 0
    if present < cfg.QUALITY_MIN_INPUTS:
        return None, present
    return points, present


def _percentile_ranks(values: list[float | None], higher_is_better: bool) -> list[float | None]:
    """Cross-sectional percentile in [0,1] where 1.0 = best; None stays None.
    Sorts so the BEST value lands at position 0, then maps position -> [1.0..0.0]."""
    present = [(i, v) for i, v in enumerate(values) if v is not None]
    if not present:
        return [None] * len(values)
    # best-first: descending when higher_is_better, ascending when lower-is-better
    ordered = sorted(present, key=lambda x: x[1], reverse=higher_is_better)
    out: list[float | None] = [None] * len(values)
    n = len(ordered)
    for pos, (idx, _v) in enumerate(ordered):
        out[idx] = 1.0 if n == 1 else 1.0 - pos / (n - 1)   # pos 0 (best) -> 1.0
    return out


def prescreen(records: list[dict]) -> list[PreScreenRow]:
    """records: list of fundamental dicts (Fundamentals.__dict__-style, or a
    subset). Returns PreScreenRow per name, rankable ones carrying a 0-100
    cross-sectional composite. Unrankable names keep a reason and score=None."""
    rows: list[PreScreenRow] = []
    for f in records:
        tk = str(f.get("ticker", "")).upper()
        val = _peg_equiv(f)
        rev = _revision_net(f)
        qpts, qpresent = _quality(f)
        missing = []
        if "valuation" in cfg.PRESCREEN_REQUIRED and val is None:
            missing.append("no valuation (PEG/fwdPE+growth)")
        if "revisions" in cfg.PRESCREEN_REQUIRED and rev is None:
            missing.append("no analyst revision data")
        row = PreScreenRow(
            ticker=tk, rankable=not missing,
            reason="; ".join(missing),
            valuation_input=val, revision_net=rev,
            quality_flags=qpts,
            fwd_pe=f.get("forward_pe"), growth=f.get("revenue_growth"),
            eps_up=f.get("eps_up_30d"), eps_down=f.get("eps_down_30d"),
            market_cap=f.get("market_cap"), sector=str(f.get("sector", "")),
        )
        rows.append(row)

    rankable = [r for r in rows if r.rankable]
    # cross-sectional percentile ranks (best = 1.0)
    val_ranks = _percentile_ranks([r.valuation_input for r in rankable], higher_is_better=False)
    rev_ranks = _percentile_ranks([r.revision_net for r in rankable], higher_is_better=True)
    # quality: normalize points to 0-1 by the max possible (3); missing -> None
    qual_norm = [None if r.quality_flags is None else r.quality_flags / 3.0 for r in rankable]
    qual_ranks = _percentile_ranks(qual_norm, higher_is_better=True)

    w = cfg.PRESCREEN_WEIGHTS
    for r, vr, rr, qr in zip(rankable, val_ranks, rev_ranks, qual_ranks):
        # a missing quality sub-rank contributes 0.5 (neutral) rather than dropping
        # the name — valuation+revisions are the REQUIRED inputs, quality is a bonus
        parts = {"valuation": vr if vr is not None else 0.5,
                 "revisions": rr if rr is not None else 0.5,
                 "quality": qr if qr is not None else 0.5}
        composite = sum(w[k] * parts[k] for k in w)
        r.prescreen_score = round(100.0 * composite, 1)
    return rows


def format_prescreen(rows: list[PreScreenRow], top_n: int = 25) -> str:
    ranked = sorted([r for r in rows if r.rankable and r.prescreen_score is not None],
                    key=lambda r: -r.prescreen_score)
    unrankable = [r for r in rows if not r.rankable]
    L = [f"  FUNDAMENTAL PRE-SCREEN — {len(ranked)} rankable / {len(unrankable)} unrankable",
         f"  {'Tkr':<7}{'preRk':>6}{'rev':>7}{'fwdPE':>7}{'grw':>7}{'qual':>6}  sector"]
    for r in ranked[:top_n]:
        rev = f"{r.eps_up or 0}/{r.eps_down or 0}"
        fpe = f"{r.fwd_pe:.0f}" if r.fwd_pe else "-"
        grw = f"{r.growth:.0%}" if r.growth is not None else "-"
        q = f"{r.quality_flags}/3" if r.quality_flags is not None else "-"
        L.append(f"  {r.ticker:<7}{r.prescreen_score:>6.1f}{rev:>7}{fpe:>7}{grw:>7}{q:>6}  {r.sector}")
    return "\n".join(L)
