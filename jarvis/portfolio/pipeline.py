"""The full screening pipeline: universe to a verified, diversified model book.

This is what runs when the operator asks for "the best stocks from the screen".
It uses every check the project has, in this order, and writes a report whose
every number passes `note check`:

  1. factor screen        quality, value, momentum, low beta over the snapshot universe
  2. candidates           top AI/tech names + top names per non-tech sector + any --include
  3. deep score           six parts incl. reverse DCF (Damodaran ERP, higher-of beta rule)
  4. filing checks        SEC vs vendor cross-check; Benford screen on the newest 10-K
                          (candidates with 0 confirmed figures are dropped as unverifiable)
  5. selection            walk down the score, skip |corr| >= threshold
  6. optimizer            max diversification under the stated constraints
  7. risk report          volatility, DR, effective bets, max pair correlation,
                          one-sigma moves, hindsight stress windows
  8. report + evidence    markdown that passes the fabrication checker

Analysis for the operator, never an order: nothing here sizes a real position
or reaches a broker (invariants 4 and 5).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

__all__ = ["PipelineOptions", "run_pipeline"]


@dataclass
class PipelineOptions:
    tech_min: float = 0.50
    tech_max: float = 0.60
    n_tech: int = 11
    n_nontech: int = 8
    tech_candidates: int = 45
    per_sector: int = 3
    corr_threshold: float = 0.70
    stock_max: float = 0.09
    stock_min: float = 0.04
    sector_max: float = 0.15
    sector_reps: int = 4          # top non-tech sectors that must be held (>= stock_min)
    core: str = "VOO"             # held at >= one share
    core_max: float = 0.30
    diversifiers: tuple[str, ...] = ("GLD", "XLU", "XLV")
    diversifier_max: float = 0.10
    account_value: float | None = None
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()


@dataclass
class PipelineResult:
    weights: pd.Series
    table: pd.DataFrame
    stats: dict
    skipped: dict[str, str]
    dropped: dict[str, str]
    evidence: dict
    report: str
    notes: list[str] = field(default_factory=list)


def _fmt_pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def run_pipeline(layer: Any, settings: Any, opts: PipelineOptions, *, log=print) -> PipelineResult:
    from jarvis.portfolio.optimize import Constraints, book_stats, max_diversification
    from jarvis.portfolio.xray import HoldingInput, xray
    from jarvis.providers import damodaran
    from jarvis.research import note
    from jarvis.research.benford import screen_filing
    from jarvis.research.crosscheck import Checker
    from jarvis.research.screen import deep_score, factor_screen, select_uncorrelated

    data = layer.data
    sectors = json.loads((data / "reference/sectors.json").read_text(encoding="utf-8"))
    damo = damodaran.load(data / "reference")
    rf_level, rf_src = layer.fred("DGS10")
    rf = rf_level / 100 if rf_level is not None else None
    notes: list[str] = []
    if damo is None:
        notes.append("Damodaran cache missing: ERP is the 5% ASSUMPTION (run jarvis refdata refresh)")
    from jarvis.portfolio.capital import read_account

    account = opts.account_value
    account_source = "Hypothetical research capital supplied by caller"
    if account is None:
        snapshot = read_account(data / "real/book.json")
        if snapshot is None:
            raise ValueError("account value UNKNOWN: refresh jarvis xray or supply hypothetical --account-value")
        account = snapshot["reported_value"]
        account_source = f"Robinhood {snapshot['number']} via jarvis xray, as of {snapshot['as_of']}"
    if isinstance(account, bool) or not math.isfinite(account) or account <= 0:
        raise ValueError("account value must be finite and positive")

    # 1. factor screen
    log("1/8 factor screen over the snapshot universe ...")
    snapshot = pd.read_parquet(data / "panels/apex_snapshot.parquet")

    def frames(sym):
        f = layer.bars.read(sym, adjustment="total_return")
        return None if f is None or f.empty else f

    scr = factor_screen(snapshot, frames, sectors, today=layer.today)
    log(f"    {len(scr)} names pass the universe rules")

    # 2. candidates
    liquid = scr[(scr.dollar_vol_m >= 100) & scr.above_sma200]
    tech = list(scr[scr.ai_tech & (scr.dollar_vol_m >= 100)].index[: opts.tech_candidates])
    nontech: list[str] = []
    for sec, g in liquid[~liquid.ai_tech].groupby("sector"):
        if sec != "UNKNOWN":
            nontech += list(g.index[: opts.per_sector])
    cands = [c for c in dict.fromkeys(tech + nontech + [s.upper() for s in opts.include])
             if c not in {x.upper() for x in opts.exclude}]
    log(f"2/8 {len(cands)} candidates ({len(tech)} tech, {len(nontech)} non-tech, {len(opts.include)} included)")

    # 3. deep score
    log("3/8 deep score: reverse DCF, peers, quality, trend, downside ...")
    priced = layer.closes_many([*cands, "SPY", opts.core, *opts.diversifiers], days=800)
    deep = deep_score(cands, scr, layer, sectors=sectors, damo=damo, rf=rf)
    log(f"    {len(deep)} scored")

    # 4. filing checks on the names that could be chosen
    log("4/8 SEC cross-check and Benford screen ...")
    checker = Checker(data, settings)
    dropped: dict[str, str] = {}
    shortlist = list(deep[deep.ai_tech].index[: opts.n_tech * 2]) + list(deep[~deep.ai_tech].index[: opts.n_nontech * 2])
    for n in shortlist:
        cc = checker.check(n)
        if isinstance(cc, str):
            deep.loc[n, "filings"] = "n/a"
            continue
        agree = sum(c.status == "AGREE" for c in cc.checks)
        deep.loc[n, "filings"] = f"{agree}/{len(cc.checks)}"
        deep.loc[n, "disagree"] = ",".join(c.metric for c in cc.disagreements)
        if cc.checks and agree == 0:
            dropped[n] = f"0 of {len(cc.checks)} filing figures confirmed"
        company = layer.company(n, refresh=False)
        if company is not None:
            b, _ = screen_filing(company)
            # Below the reliable sample size a verdict is noise; say so instead.
            low = any("low sample" in x for x in b.notes)
            deep.loc[n, "benford"] = f"low sample, n={b.n}" if low else b.verdict
    ranked = deep.drop(index=[d for d in dropped if d in deep.index])

    # 5. selection
    log("5/8 correlation-capped selection ...")
    R = pd.DataFrame({n: priced[n].series for n in ranked.index if n in priced and priced[n].known}
                     ).pct_change(fill_method=None).tail(252)
    chosen, skipped = select_uncorrelated(ranked, R, quotas={True: opts.n_tech, False: opts.n_nontech},
                                          threshold=opts.corr_threshold)
    full = ranked[(ranked.n_components == 6) & ~ranked.ai_tech]
    reps = [n for n in full.groupby("sector").head(1).index[: opts.sector_reps]]
    names = list(dict.fromkeys([opts.core, *chosen, *reps, *opts.diversifiers]))
    names = [n for n in names if n in priced and priced[n].known]

    # 6. optimizer
    log("6/8 maximum-diversification optimizer ...")
    returns = pd.DataFrame({n: priced[n].series for n in names}).pct_change(fill_method=None).dropna().tail(252)
    tech_names = [n for n in names if n in ranked.index and bool(ranked.loc[n, "ai_tech"])]
    core_floor = float(priced[opts.core].last) / account
    c = Constraints(default_max=opts.stock_max, drop_below=opts.stock_min)
    c.lower[opts.core], c.upper[opts.core] = core_floor, opts.core_max
    for d in opts.diversifiers:
        c.upper[d] = opts.diversifier_max
    for r in reps:
        c.lower[r] = opts.stock_min
    c.groups.append((tech_names, opts.tech_min, opts.tech_max))
    for sec in {ranked.loc[n, "sector"] for n in names if n in ranked.index and n not in tech_names}:
        members = [n for n in names if n in ranked.index and n not in tech_names and ranked.loc[n, "sector"] == sec]
        c.groups.append((members, 0.0, opts.sector_max))
    weights, _msg = max_diversification(returns, c)
    stats = book_stats(returns, weights)

    # 7. risk report
    log("7/8 risk report ...")
    closes = pd.DataFrame({n: priced[n].series for n in [*weights.index, "SPY"]})
    rep = xray([HoldingInput(n, x * account / float(closes[n].dropna().iloc[-1])) for n, x in weights.items()],
               0.0, closes, as_of=layer.today, vix=None)
    stress = {}
    for label, start in (("1 month", layer.today - dt.timedelta(days=31)), ("3 months", layer.today - dt.timedelta(days=92))):
        tot = 0.0
        for n, x in weights.items():
            s = priced[n].series
            a = s[s.index <= pd.Timestamp(start)]
            tot += x * (float(s.iloc[-1]) / float(a.iloc[-1]) - 1) if len(a) else 0.0
        stress[label] = tot

    # 8. report + evidence
    log("8/9 report ...")
    table = pd.DataFrame(index=weights.index)
    table["weight"] = weights
    table["risk_share"] = pd.Series(stats["risk_share"])
    for col in ("sector", "score", "filings", "benford", "pe", "fcf_yield", "implied", "rev_cagr", "safety",
                "mom", "beta", "dd52", "discount", "price"):
        if col in ranked.columns:
            table[col] = ranked[col].reindex(table.index)
    items = []

    def add(key, value, source, unit="ratio"):
        if value is not None and not (isinstance(value, float) and not math.isfinite(value)):
            items.append({"key": key, "value": float(value), "unit": unit, "source": source})

    for n, row in table.iterrows():
        for col in ("weight", "risk_share", "score", "pe", "fcf_yield", "implied", "rev_cagr", "safety",
                    "mom", "beta", "dd52", "discount", "price"):
            v = row.get(col)
            if v is not None and pd.notna(v):
                add(f"{n}.{col}", v, ranked.loc[n, "discount_source"] if col == "discount" and n in ranked.index
                    else "jarvis pipeline", "$" if col == "price" else "ratio")
    corr_all = R.corr()
    for n, why in skipped.items():
        other = why.rsplit(" ", 1)[-1]
        if n in corr_all and other in corr_all:
            add(f"skipped.{n}.{other}", float(corr_all.loc[n, other]), "252 daily returns")
    for n in table.index:
        if n in ranked.index and "benford" in ranked.columns and str(ranked.loc[n, "benford"]).startswith("low sample, n="):
            add(f"{n}.benford_n", float(str(ranked.loc[n, "benford"]).split("=")[1]), "Benford sample size", "count")
    for k in ("vol", "weighted_avg_vol", "DR", "eff_bets", "max_risk_share", "avg_pair_corr", "max_pair_corr"):
        add(f"book.{k}", stats[k], "max-diversification optimizer, 252 daily returns, 30% shrinkage")
    for k, v in stress.items():
        add(f"stress.{k}", v, "buy-and-hold of the weights (hindsight)")
    for m in rep.moves:
        add(f"move.{m['horizon']}", m["account_realised"], "X-ray one-sigma, own volatility", "$")
    add("account", account, account_source, "$")
    add("rule.corr", opts.corr_threshold, "selection rule")
    add("rule.tech_min", opts.tech_min, "constraint")
    add("rule.tech_max", opts.tech_max, "constraint")
    add("rule.stock_max", opts.stock_max, "constraint")
    add("rule.stock_min", opts.stock_min, "constraint")
    add("book.tech_share", float(weights.reindex(tech_names).fillna(0).sum()), "sum of tech weights")
    add("book.beta_spy", rep.book.account_beta if rep.book else None, "X-ray, 6 months")
    add("universe", float(len(scr)), "factor screen", "count")
    add("candidates", float(len(cands)), "pipeline", "count")
    add("scored", float(len(deep)), "pipeline", "count")
    if rf is not None:
        add("rf", rf, rf_src)
    if damo:
        add("erp", damo["erp"], f"Damodaran US ERP, {damo['erp_updated']}")
    # 9. context: macro regime and catalysts for the chosen names (no LLM)
    log("9/9 macro regime and catalysts ...")
    from jarvis.research import context as ctx

    panel = ctx.macro_panel(layer.stack, today=layer.today)
    flags, regime = ctx.regime_flags(panel)
    for m in panel:
        if m.value is not None:
            add(f"macro.{m.series}", m.value, f"FRED {m.series} {m.date}", "level")
        if m.percentile_10y is not None:
            add(f"macro.{m.series}.pct10y", m.percentile_10y, f"FRED {m.series}, 10-year percentile")
        if m.change_3m is not None:
            add(f"macro.{m.series}.chg3m", m.change_3m, f"FRED {m.series}, 3-month change", "level")
    stocks = [n for n in weights.index if n in ranked.index]
    try:
        events, _ = ctx.collect(layer, settings, stocks, days=14,
                                log=ctx.EventLog(data / "live/catalysts.jsonl"))
    except Exception as exc:  # context must not sink the book
        events = []
        notes.append(f"catalysts unavailable ({type(exc).__name__})")
    evidence = {"symbol": "PIPELINE", "items": items,
                "not_checked": [f"{k}: {v}" for k, v in dropped.items()] + [f"skipped {k}: {v}" for k, v in skipped.items()] + notes}

    L = [f"# Model book from the full pipeline, {layer.today}", "", "Evidence: `{EVIDENCE}`", "",
         "> Rules-based analysis, not a recommendation and not an order. Every number below traces to the",
         "> evidence file; verify with `jarvis note check`.", "",
         f"Universe {len(scr)} names; {len(cands)} candidates; {len(deep)} scored; account ${account:,.2f}.",
         account_source,
         f"Tech sleeve {_fmt_pct(float(weights.reindex(tech_names).fillna(0).sum()))} "
         f"(rule {_fmt_pct(opts.tech_min, 0)} to {_fmt_pct(opts.tech_max, 0)}); max pair correlation "
         f"{stats['max_pair_corr']:.2f} ({stats['max_pair'][0]} and {stats['max_pair'][1]}; rule below {opts.corr_threshold:.2f}).", "",
         "| Holding | Weight | Risk share | Sector | Score | Filings | Benford | P/E | FCF yield | Implied growth | Revenue 3y | Zero-growth DCF / price |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def p(v, d=1):
        return _fmt_pct(v, d) if v is not None and pd.notna(v) else "-"

    def txt(v):
        return str(v) if v is not None and pd.notna(v) else "-"

    for n, r in table.iterrows():
        if pd.notna(r.get("score")):
            cells = [n, p(r.get("weight")), p(r.get("risk_share")), txt(r.get("sector")), f"{r.get('score'):.2f}",
                     txt(r.get("filings")), txt(r.get("benford")),
                     f"{r.get('pe'):.1f}x" if pd.notna(r.get("pe")) else "-", p(r.get("fcf_yield")),
                     p(r.get("implied")), p(r.get("rev_cagr")),
                     f"{r.get('safety'):.2f}" if pd.notna(r.get("safety")) else "-"]
        else:
            cells = [n, p(r.get("weight")), p(r.get("risk_share")), "ETF"] + ["-"] * 8
        L.append("| " + " | ".join(cells) + " |")
    L += ["", f"Volatility {_fmt_pct(stats['vol'])}; diversification ratio {stats['DR']:.2f}; effective bets "
          f"{stats['eff_bets']:.1f}; largest risk share {_fmt_pct(stats['max_risk_share'])}; beta vs SPY "
          + (f"{rep.book.account_beta:.2f}." if rep.book and rep.book.account_beta is not None else "UNKNOWN."),
          "One-sigma moves: " + "; ".join(f"{m['horizon']} +/-${m['account_realised']:,.0f}" for m in rep.moves) + "."
          if rep.moves else "Account moves UNKNOWN (incomplete risk coverage).",
          "Hindsight stress: " + "; ".join(f"{k} {v * 100:+.2f}%" for k, v in stress.items()) + " (UNVERIFIED as a forecast).",
          "", f"## Macro regime: {regime}", "",
          "| Indicator | Latest | Date | 10-year percentile | 3-month change |", "|---|---|---|---|---|"]
    for m in panel:
        L.append(f"| {m.label} | {'UNKNOWN' if m.value is None else f'{m.value:,.2f}'} | {m.date or '-'} | "
                 f"{'-' if m.percentile_10y is None else f'{m.percentile_10y:.0%}'} | "
                 f"{'-' if m.change_3m is None else f'{m.change_3m:+,.2f}'} |")
    L += [""] + [f"- Flag: {f}" for f in flags] + ["", "## Catalysts, last 14 days (filings first)", ""]
    shown = 0
    for n in stocks:
        mine = [e for e in events if e.symbol == n and e.materiality in ("high", "medium")]
        mine.sort(key=lambda e: (not e.kind.startswith("filing"), e.materiality != "high", e.time))
        for e in mine[:3]:
            tag = "FILED" if e.kind.startswith("filing") else ("CONFIRMED" if e.confirmed else "UNVERIFIED")
            L.append(f"- {n} [{tag}, {e.materiality}] {e.time[:10]}: {e.title[:120]}")
            add(f"event.{n}.{shown}", 1.0, f"{e.source}: {e.title}", "count")  # its text is tool output
            shown += 1
    if not shown:
        L.append("- No high or medium events for the chosen names.")
    L += ["", "Headlines are claims; FILED is an SEC 8-K; none of this changed the ranking.",
          "", "## What was not checked", ""]
    L += [f"- {x}" for x in evidence["not_checked"]] or ["- nothing flagged"]
    L += ["- Headline claims are UNVERIFIED unless an 8-K confirms them; read the filing before acting.", ""]
    report = "\n".join(L)
    note.bind_report(evidence, report, as_of=layer.today.isoformat())
    return PipelineResult(weights=weights, table=table, stats=stats, skipped=skipped, dropped=dropped,
                          evidence=evidence, report=report, notes=notes)
