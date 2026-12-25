"""Tests for tech_lenses: software economics and the semiconductor cycle.
Pure: statements are injected as DataFrames, no network."""

import pandas as pd
import pytest

import business_profile as bp
import evaluate_stock as es
import sector_lenses as sl
import tech_lenses as tl

COLS = [pd.Timestamp(f"{y}-12-31") for y in (2025, 2024, 2023, 2022)]
QCOLS = [pd.Timestamp(d) for d in ("2026-09-30", "2026-06-30", "2026-03-31",
                                   "2025-12-31", "2025-09-30")]


def _df(cols, **rows):
    """rows: name -> latest-first list (None = missing)."""
    return pd.DataFrame({c: {k: v[i] if i < len(v) else None for k, v in rows.items()}
                         for i, c in enumerate(cols)}).astype(float)


# --- helpers ----------------------------------------------------------------- #
def test_series_handles_nan_and_missing_rows():
    df = _df(COLS, **{"A": [1, None, 3, 4]})
    assert tl.series(df, "Z", "A") == [1.0, None, 3.0, 4.0]
    assert tl.series(df, "Z") == [] and tl.series(None, "A") == []


def test_revenue_falls_back_to_gross_profit_plus_cogs():
    df = _df(COLS, **{"Gross Profit": [60, 50], "Cost Of Revenue": [40, 30]})
    assert tl.revenue_series(df)[:2] == [100.0, 80.0]
    df2 = _df(COLS, **{"Total Revenue": [7, 6], "Gross Profit": [1, 1],
                       "Cost Of Revenue": [1, 1]})
    assert tl.revenue_series(df2)[:2] == [7.0, 6.0]


# --- software ---------------------------------------------------------------- #
def test_rule_of_40_before_and_after_stock_pay():
    m = tl.software_math(rev=[125, 100], fcf=[30], sbc=[25], shares=[103, 100],
                         gp=[95], ev_to_rev=20)
    assert m["growth"] == pytest.approx(0.25) and m["fcf_margin"] == pytest.approx(0.24)
    assert m["rule40"] == pytest.approx(49) and m["rule40_after_sbc"] == pytest.approx(29)
    assert m["dilution"] == pytest.approx(0.03)
    assert m["ev_rev_per_growth_pt"] == pytest.approx(20 / 25)


def test_reads_call_out_rule_of_40_bought_with_stock():
    m = tl.software_math([125, 100], [30], [25], [103, 100], [95], 40)
    reads = " | ".join(tl.software_reads(m))
    assert "only by paying staff in stock" in reads
    assert "20% of revenue" in reads and "diluted" in reads
    assert "priced well ahead" in reads                     # 40/25 = 1.6 > 1.0


def test_reads_for_a_mature_buyback_compounder():
    m = tl.software_math([118, 100], [20], [4], [99, 100], [68], 10)
    reads = " | ".join(tl.software_reads(m))
    assert "below the Rule of 40" in reads
    assert "buybacks exceed stock pay" in reads
    assert "priced well ahead" not in reads                 # 10/18 = 0.56
    assert "stock-based pay" not in reads


def test_software_math_degrades_without_revenue():
    m = tl.software_math([], [1], [1], [], [], None)
    assert m["rule40"] is None and m["growth"] is None


def _software_fin():
    return {"a_is": _df(COLS, **{"Gross Profit": [75, 60], "Cost Of Revenue": [25, 20]}),
            "a_cf": _df(COLS, **{"Free Cash Flow": [26, 20],
                                 "Stock Based Compensation": [23, 18]}),
            "a_bs": _df(COLS, **{"Ordinary Shares Number": [1022, 1000]})}


def test_software_lens_from_injected_statements():
    prof = bp.BusinessProfile("CRWD", "software", info={"enterpriseToRevenue": 45})
    out = tl.software_lens(prof, fin=_software_fin())
    txt = "\n".join(out["lines"])
    assert out["available"] and out["synth"] == {"rule40": 51, "rule40_after_sbc": 28}
    assert "Rule of 40: 51 | after stock pay: 28 | net dilution: +2.2%/yr" in txt
    assert "EV/revenue 45.0x = 1.80x per point of growth" in txt
    assert "net revenue retention" in txt                      # honest gaps listed


def test_software_lens_unavailable_without_statements():
    out = tl.software_lens(bp.BusinessProfile("X", "software"), fin={})
    assert out["available"] is False


# --- semiconductors ---------------------------------------------------------- #
def test_dio_definition():
    assert tl.dio(50, 365, 365) == pytest.approx(50)
    assert tl.dio(10, 0, 365) is None and tl.dio(None, 10, 365) is None


def _semi_args(**over):
    a = dict(a_rev=[100, 80, 90, 70], a_cogs=[50, 45, 50, 40], a_inv=[20, 15, 18, 14],
             a_capex=[-8, -6, -7, -5], a_gp=[50, 35, 40, 30],
             q_rev=[], q_cogs=[], q_inv=[])
    a.update(over)
    return a


def test_late_cycle_inventory_build_flags():
    # inventory +80% vs revenue +10%, inventory days far above median
    m = tl.semi_math(**_semi_args(a_rev=[110, 100, 95, 90], a_cogs=[60, 55, 52, 50],
                                  a_inv=[36, 20, 19, 18]))
    reads, late = tl.semi_reads(m)
    txt = " | ".join(reads)
    assert "building faster than sales" in txt and "elevated" in txt
    assert late >= 2


def test_upcycle_lean_inventory_is_not_a_flag():
    m = tl.semi_math(**_semi_args(a_rev=[200, 100, 90, 85], a_cogs=[80, 60, 55, 50],
                                  a_inv=[22, 20, 19, 18],
                                  a_gp=[120, 40, 35, 35]))
    reads, late = tl.semi_reads(m)
    txt = " | ".join(reads)
    assert "lean inventory while sales grow" in txt
    assert "multi-year high" in txt          # margin 60% vs 39-41%: the one flag
    assert late == 1


def test_inventory_vs_sales_is_a_ratio_not_a_difference():
    # AVGO-like: inventory +107% vs revenue +86% is only ~11% ahead -> no flag
    m = tl.semi_math(**_semi_args(a_rev=[186, 100, 90, 85], a_inv=[20.7, 10, 9, 9]))
    reads, _ = tl.semi_reads(m)
    assert not any("building faster" in r for r in reads)


def test_flat_margins_never_called_a_cycle_high():
    # AMAT-like: 47-49% for four years -> no "high" read (range < 8 pts)
    m = tl.semi_math(**_semi_args(a_gp=[49, 47.5, 47, 47.5], a_rev=[100, 100, 100, 100],
                                  a_cogs=[51, 52, 53, 52]))
    reads, _ = tl.semi_reads(m)
    assert not any("multi-year" in r for r in reads)


def test_capex_build_flag():
    m = tl.semi_math(**_semi_args(a_capex=[-30, -8, -7, -9]))
    reads, late = tl.semi_reads(m)
    assert any("capacity build" in r for r in reads) and late >= 1


def test_quarterly_data_preferred_for_inventory_and_yoy():
    m = tl.semi_math(**_semi_args(q_rev=[40, 38, 35, 30, 20], q_cogs=[20, 19, 18, 16, 12],
                                  q_inv=[24, 22, 21, 20, 12]))
    assert m["basis"] == "latest quarter"
    assert m["dio_now"] == pytest.approx(24 / 20 * 91.25)
    assert m["inv_growth"] == pytest.approx(1.0) and m["rev_growth"] == pytest.approx(1.0)


def test_semiconductor_lens_from_injected_statements():
    fin = {"a_is": _df(COLS, **{"Gross Profit": [50, 35, 40, 30],
                                "Cost Of Revenue": [50, 45, 50, 40]}),
           "a_cf": _df(COLS, **{"Capital Expenditure": [-8, -6, -7, -5]}),
           "a_bs": _df(COLS, **{"Inventory": [20, 15, 18, 14]}),
           "q_is": _df(QCOLS, **{"Gross Profit": [14, 13, 12, 11, 10],
                                 "Cost Of Revenue": [12, 12, 11, 11, 10]}),
           "q_bs": _df(QCOLS, **{"Inventory": [21, 20, 20, 19, 19]})}
    prof = bp.BusinessProfile("AMAT", "semiconductor",
                              industry="Semiconductor Equipment & Materials")
    out = tl.semiconductor_lens(prof, fin=fin)
    txt = "\n".join(out["lines"])
    assert out["available"] and "semi_late_cycle_flags" in out["synth"]
    assert "NOT a timing signal" in txt
    assert "chipmakers' capex plans" in txt                    # equipment-maker note
    assert "book-to-bill" in txt


def test_semiconductor_lens_unavailable_without_statements():
    out = tl.semiconductor_lens(bp.BusinessProfile("X", "semiconductor"), fin={})
    assert out["available"] is False


# --- registry + verdict wiring ----------------------------------------------- #
def test_registry_routes_ctx_to_the_right_lens():
    prof = bp.BusinessProfile("CRWD", "software", info={"enterpriseToRevenue": 45})
    res = sl.run_lenses(prof, software={"fin": _software_fin()})
    assert res["ran"] == ["software"] and res["synth"]["rule40"] == 51


def test_verdict_line_carries_tech_reads():
    v = es._synthesize({"archetype": "software", "rule40": 51, "rule40_after_sbc": 28})
    assert "Rule of 40: 51 (28 after stock pay)" in str(v)
    v = es._synthesize({"archetype": "semiconductor", "semi_late_cycle_flags": 2})
    assert "2 late-cycle flags" in str(v)
