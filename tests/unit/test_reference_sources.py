"""Damodaran and JKP providers: parsing, mapping and the factor set, with no network."""

from __future__ import annotations

import datetime as dt
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from jarvis.providers import damodaran, jkp
from jarvis.research.factor_model import FACTOR_NAMES, FactorSet, attribute, jkp_factor_set

WACC_HTML = """<html><body><p>Date of Analysis : Data used is as of January 2026</p><table>
<tr><td>Industry Name</td><td>Number of Firms</td><td>Beta</td><td>Cost of Equity</td><td>E/(D+E)</td>
<td>Std Dev in Stock</td><td>Cost of Debt</td><td>Tax Rate</td><td>After-tax Cost of Debt</td><td>D/(D+E)</td><td>Cost  of Capital</td></tr>
<tr><td>Semiconductor</td><td>68</td><td>1.52</td><td>11.62%</td><td>96%</td><td>50%</td><td>5.29%</td><td>5%</td><td>3.97%</td><td>4%</td><td>11.30%</td></tr>
<tr><td>Utility  (General)</td><td>15</td><td>0.24</td><td>5.10%</td><td>60%</td><td>20%</td><td>5.29%</td><td>20%</td><td>3.97%</td><td>40%</td><td>4.70%</td></tr>
<tr><td>Total Market</td><td>5994</td><td>0.91</td><td>8.02%</td><td>74%</td><td>48%</td><td>5.29%</td><td>8%</td><td>3.97%</td><td>26%</td><td>6.96%</td></tr>
</table><p>Last Updated in January 2026 By Aswath Damodaran</p></body></html>"""

CTRY_HTML = """<html><body><p>Last updated: January 5, 2026</p><table>
<tr><td>Country</td><td>Moody's rating</td><td>Adj. Default  Spread</td><td>Country Risk  Premium</td>
<td>Equity Risk  Premium</td><td>Corporate Tax  Rate</td><td>Sovereignn  CDS</td><td>ERP based on  sovereign CDSS</td></tr>
<tr><td>Uruguay</td><td>Baa1</td><td>1.36%</td><td>2.07%</td><td>6.30%</td><td>25%</td><td>0.63%</td><td>5.19%</td></tr>
<tr><td>United States</td><td>Aa1</td><td>0.23%</td><td>0.23%</td><td>4.46%</td><td>25%</td><td>0.30%</td><td>4.69%</td></tr>
</table></body></html>"""


def test_wacc_rows_are_parsed_and_totals_skipped():
    out = damodaran.parse_wacc(WACC_HTML)
    assert out["updated"] == "January 2026"
    assert out["industries"]["Semiconductor"]["beta"] == pytest.approx(1.52)
    assert out["industries"]["Utility (General)"]["cost_of_capital"] == pytest.approx(0.047)
    assert "Total Market" not in out["industries"]


def test_us_equity_risk_premium_and_its_date():
    out = damodaran.parse_country_premiums(CTRY_HTML)
    assert out["erp"] == pytest.approx(0.0446) and out["updated"] == "January 5, 2026"


def test_refresh_writes_a_cache_that_load_reads(tmp_path):
    pages = {damodaran.WACC_URL: WACC_HTML, damodaran.CTRY_URL: CTRY_HTML}
    damodaran.refresh(tmp_path, fetch=pages.__getitem__)
    data = damodaran.load(tmp_path)
    assert data["erp"] == pytest.approx(0.0446)
    beta, source = damodaran.industry_beta(data, "3674")
    assert beta == pytest.approx(1.52)
    assert "Semiconductor" in source and "SIC 3674 mapped by JARVIS" in source and "January 2026" in source


@pytest.mark.parametrize("sic,industry", [
    ("3674", "Semiconductor"), ("7372", "Software (System & Application)"), ("3679", "Electronics (General)"),
    ("6022", "Banks (Regional)"), ("4911", "Utility (General)"), ("2111", "Tobacco"), ("6798", "R.E.I.T."),
    ("9999", None), (None, None), ("", None),
])
def test_sic_mapping(sic, industry):
    assert damodaran.industry_for_sic(sic) == industry


def test_unmapped_or_missing_industry_gives_no_beta():
    data = {"industries": {"Semiconductor": {"beta": 1.52}}, "industries_updated": "January 2026"}
    assert damodaran.industry_beta(data, "9999") is None
    assert damodaran.industry_beta(data, "2111") is None  # Tobacco not in this cache


def _jkp_zip():
    rows = []
    for d in pd.bdate_range("2025-01-02", periods=60):
        for theme, r in (("value", 0.001), ("momentum", -0.002), ("quality", 0.0005)):
            rows.append({"location": "usa", "name": theme, "freq": "daily", "weighting": "vw_cap",
                         "n_factors": 5, "date": d.date().isoformat(), "ret": r})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[usa]_[all_themes]_[daily]_[vw_cap].csv", pd.DataFrame(rows).to_csv(index=False))
    return buf.getvalue()


def test_jkp_long_file_becomes_one_column_per_theme(tmp_path):
    jkp.refresh(tmp_path, fetch=lambda url: _jkp_zip())
    wide = jkp.load(tmp_path)
    assert list(wide.columns) == ["JKP_momentum", "JKP_quality", "JKP_value"]
    assert len(wide) == 60 and isinstance(wide.index[0], dt.date)
    assert wide["JKP_value"].iloc[0] == pytest.approx(0.001)


def test_jkp_factor_set_uses_market_from_ff_and_recovers_a_theme_loading():
    rng = np.random.default_rng(5)
    dates = [d.date() for d in pd.bdate_range("2024-01-02", periods=400)]
    ff = pd.DataFrame({"Mkt-RF": rng.normal(0, 0.01, 400), "SMB": rng.normal(0, 0.005, 400),
                       "HML": 0.0, "RMW": 0.0, "CMA": 0.0, "Mom": 0.0, "RF": 0.0001}, index=dates)
    themes = pd.DataFrame({"JKP_value": rng.normal(0, 0.006, 400), "JKP_quality": rng.normal(0, 0.004, 400)},
                          index=dates)
    fs = jkp_factor_set(ff, themes)
    assert fs.available() == ["Mkt-RF", "JKP_quality", "JKP_value"]  # SMB etc. deliberately absent
    y = 1.1 * ff["Mkt-RF"] + 0.8 * themes["JKP_value"] + ff["RF"] + rng.normal(0, 0.001, 400)
    res = attribute(y.values, dates, fs)
    assert res.betas["JKP_value"] == pytest.approx(0.8, abs=0.05)
    assert res.betas["Mkt-RF"] == pytest.approx(1.1, abs=0.05)


def test_ff_set_is_unchanged_by_jkp_support():
    dates = [dt.date(2025, 1, 2) + dt.timedelta(days=i) for i in range(3)]
    frame = pd.DataFrame({n: [0.0] * 3 for n in (*FACTOR_NAMES, "RF")}, index=dates)
    assert FactorSet(frame).available() == list(FACTOR_NAMES)
