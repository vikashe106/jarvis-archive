"""Tests for the EDGAR-native survivorship-harder insider study + price_source.
Pure/injected — no network, no $HOME pollution."""

import pandas as pd
import pytest

import price_source as ps
import insider_edge_study2 as s2
import insider_signal as ins
import insider_edge_study as ies


# --- price_source pure parsing ---------------------------------------------- #
def test_parse_stooq_csv_ok():
    csv = ("Date,Open,High,Low,Close,Volume\n"
           "2024-01-02,10,11,9,10.5,1000\n"
           "2024-01-03,10.5,12,10,11.0,2000\n")
    df = ps._parse_stooq_csv(csv)
    assert df is not None and len(df) == 2
    assert df["Close"].iloc[-1] == 11.0
    assert list(df.columns) == ps._COLS


def test_parse_stooq_csv_rejects_botwall_and_empty():
    assert ps._parse_stooq_csv("<!DOCTYPE html><html>bot wall</html>") is None
    assert ps._parse_stooq_csv("Access denied") is None
    assert ps._parse_stooq_csv("") is None
    assert ps._parse_stooq_csv("No data") is None


def test_normalize_flattens_multiindex_and_sorts():
    idx = pd.to_datetime(["2024-01-03", "2024-01-02"])
    df = pd.DataFrame({("Close", "X"): [2.0, 1.0], ("Open", "X"): [2, 1]}, index=idx)
    out = ps._normalize(df)
    assert "Close" in out.columns and out.index.is_monotonic_increasing
    assert "Volume" in out.columns           # filled when absent


def test_get_history_uses_cache_and_records_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "CACHE", tmp_path)
    calls = {"n": 0}

    def fake_backend(t, start, end):
        calls["n"] += 1
        return None                          # simulate an unpriceable (delisted) name

    monkeypatch.setattr(ps, "BACKENDS", [("fake", fake_backend)])
    assert ps.get_history("DEADCO") is None
    assert ps.get_history("DEADCO") is None  # second call served from miss-cache
    assert calls["n"] == 1                    # backend hit only once (dead ticker not re-hammered)


def test_get_history_returns_cached_dataframe_without_refetch(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "CACHE", tmp_path)
    idx = pd.bdate_range("2024-01-01", periods=40)
    good = pd.DataFrame({c: 1.0 for c in ps._COLS}, index=idx)
    calls = {"n": 0}

    def once(t, start, end):
        calls["n"] += 1
        return good

    monkeypatch.setattr(ps, "BACKENDS", [("fake", once)])
    first = ps.get_history("LIVECO")
    second = ps.get_history("LIVECO")          # must come from cache, not the backend
    assert first is not None and second is not None
    assert len(second) == 40 and calls["n"] == 1   # regression: cache-hit must not raise on DataFrame


# --- form.idx parsing ------------------------------------------------------- #
def test_parse_form_idx_extracts_form4_rows_only():
    body = (
        "Form Type   Company Name        CIK        Date Filed  File Name\n"
        "----------------------------------------------------------------\n"
        "4           1 800 FLOWERS COM INC   1084869    2020-02-28  edgar/data/1084869/0001-20-1.txt\n"
        "4           SOME OTHER CORP         222        2020-03-01  edgar/data/222/0002-20-2.txt\n"
        "10-K        BIG CO INC              333        2020-03-02  edgar/data/333/0003-20-3.txt\n"
        "8-K         BIG CO INC              333        2020-03-02  edgar/data/333/0004-20-4.txt\n")
    rows = s2.parse_form_idx(body)
    assert len(rows) == 2                      # only the two Form 4 lines
    assert rows[0] == ("1084869", "2020-02-28", "edgar/data/1084869/0001-20-1.txt")
    assert all(p.endswith(".txt") for _, _, p in rows)


# --- Form 4 extraction (symbol + open-market buy) --------------------------- #
_FORM4_BUY = """<SEC-HEADER>junk</SEC-HEADER>
<ownershipDocument>
  <issuerTradingSymbol>DEAD</issuerTradingSymbol>
  <reportingOwner><reportingOwnerName>Jane Insider</reportingOwnerName>
    <reportingOwnerRelationship><isOfficer>1</isOfficer>
      <officerTitle>Chief Executive Officer</officerTitle></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTransaction>
    <transactionCode>P</transactionCode>
    <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
    <transactionShares><value>10000</value></transactionShares>
    <transactionPricePerShare><value>5.00</value></transactionPricePerShare>
    <transactionDate><value>2020-02-27</value></transactionDate>
  </nonDerivativeTransaction>
</ownershipDocument>
trailing junk"""


def test_extract_form4_symbol_and_buy():
    sym, txns = s2.extract_form4(_FORM4_BUY)
    assert sym == "DEAD"
    assert len(txns) == 1
    t = txns[0]
    assert t.open_market_buy and t.value == 50000.0
    assert "chief executive" in t.title.lower()


def test_extract_form4_handles_missing_symbol():
    no_sym = _FORM4_BUY.replace("<issuerTradingSymbol>DEAD</issuerTradingSymbol>", "")
    sym, txns = s2.extract_form4(no_sym)
    assert sym is None and len(txns) == 1     # txns still parse; symbol just absent


# --- pricing + coverage (the survivorship-gap measurement) ------------------ #
def _synthetic_prices(start="2019-01-01", n=900, slope=0.0005):
    idx = pd.bdate_range(start, periods=n)
    close = pd.Series([100 * (1 + slope) ** i for i in range(n)], index=idx)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1e6}, index=idx)


def test_price_events_counts_unpriceable_as_gap(monkeypatch):
    raw = [
        {"ticker": "LIVE", "cik": "1", "filing_date": "2020-02-03", "value": 60000,
         "owner": "A", "title": "CEO", "is_ceo_cfo": True},
        {"ticker": "DEAD", "cik": "2", "filing_date": "2020-02-03", "value": 60000,
         "owner": "B", "title": "Director", "is_ceo_cfo": False},
    ]
    prices = {"SPY": _synthetic_prices(), "LIVE": _synthetic_prices(slope=0.001)}

    def fake_hist(tk, years=11):
        return prices.get(tk)                 # DEAD -> None (delisted, unpriceable)

    monkeypatch.setattr(s2.ps, "get_history", fake_hist)
    events, cov = s2.price_events(raw)
    assert cov.n_events == 2
    assert cov.n_priced == 1 and cov.n_unpriced == 1
    assert cov.unpriced_tickers == ["DEAD"]
    assert cov.event_gap == 0.5 and cov.name_gap == 0.5
    assert len(events) == 1 and isinstance(events[0], ies.BuyEvent)
    # forward excess is computed (LIVE rises faster than flat SPY)
    assert events[0].fwd[10] == pytest.approx(events[0].fwd[10])  # finite


def test_price_events_feeds_run_study(monkeypatch):
    raw = [{"ticker": "LIVE", "cik": "1", "filing_date": f"2020-0{m}-03",
            "value": 60000, "owner": f"O{m}", "title": "CEO", "is_ceo_cfo": True}
           for m in range(1, 7)]
    prices = {"SPY": _synthetic_prices(), "LIVE": _synthetic_prices(slope=0.0015)}
    monkeypatch.setattr(s2.ps, "get_history", lambda tk, years=11: prices.get(tk))
    events, cov = s2.price_events(raw)
    res = ies.run_study(events)
    assert res and "any open-market buy" in res
    assert res["any open-market buy"][10]["n"] == cov.n_priced


# --- quarter range parsing -------------------------------------------------- #
def test_parse_quarters_inclusive_range():
    qs = s2.parse_quarters("2019Q3:2020Q2")
    assert qs == [(2019, 3), (2019, 4), (2020, 1), (2020, 2)]


# --- bulk SEC dataset parsing ----------------------------------------------- #
def test_norm_date_sec_format():
    assert s2._norm_date("31-MAR-2016") == "2016-03-31"
    assert s2._norm_date("05-JAN-2021") == "2021-01-05"
    assert s2._norm_date("2020-02-03") == "2020-02-03"   # ISO passthrough


def test_is_ceo_cfo_titles():
    assert s2._is_ceo_cfo("Chief Executive Officer")
    assert s2._is_ceo_cfo("CFO and Director")
    assert s2._is_ceo_cfo("President")
    assert not s2._is_ceo_cfo("VP of Sales")
    assert not s2._is_ceo_cfo("")


def _make_bulk_zip(submission_rows, owner_rows, trans_rows):
    """Build an in-memory Form345-style ZIP from row dicts (pure test helper)."""
    import io as _io, zipfile as _zip, csv as _csv

    def _tsv(header, rows):
        buf = _io.StringIO()
        w = _csv.DictWriter(buf, fieldnames=header, delimiter="\t",
                            extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        return buf.getvalue()

    sub_h = ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
             "ISSUERNAME", "ISSUERTRADINGSYMBOL"]
    own_h = ["ACCESSION_NUMBER", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]
    trn_h = ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
             "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"]
    bio = _io.BytesIO()
    with _zip.ZipFile(bio, "w") as zf:
        zf.writestr("SUBMISSION.tsv", _tsv(sub_h, submission_rows))
        zf.writestr("REPORTINGOWNER.tsv", _tsv(own_h, owner_rows))
        zf.writestr("NONDERIV_TRANS.tsv", _tsv(trn_h, trans_rows))
    return bio.getvalue()


def test_parse_bulk_zip_keeps_only_open_market_buys():
    subs = [
        {"ACCESSION_NUMBER": "A1", "FILING_DATE": "31-MAR-2016", "DOCUMENT_TYPE": "4",
         "ISSUERTRADINGSYMBOL": "DEAD"},                      # a buy, Form 4
        {"ACCESSION_NUMBER": "A2", "FILING_DATE": "31-MAR-2016", "DOCUMENT_TYPE": "4",
         "ISSUERTRADINGSYMBOL": "SELL"},                      # a sale -> excluded
        {"ACCESSION_NUMBER": "A3", "FILING_DATE": "31-MAR-2016", "DOCUMENT_TYPE": "3",
         "ISSUERTRADINGSYMBOL": "FORM3"},                     # Form 3 -> excluded
        {"ACCESSION_NUMBER": "A4", "FILING_DATE": "31-MAR-2016", "DOCUMENT_TYPE": "4",
         "ISSUERTRADINGSYMBOL": "TINY"},                      # buy below $25k -> excluded
        {"ACCESSION_NUMBER": "A5", "FILING_DATE": "31-MAR-2016", "DOCUMENT_TYPE": "4",
         "ISSUERTRADINGSYMBOL": ""},                          # buy but no ticker -> excluded
    ]
    owners = [
        {"ACCESSION_NUMBER": "A1", "RPTOWNERNAME": "Jane CEO", "RPTOWNER_TITLE": "Chief Executive Officer"},
        {"ACCESSION_NUMBER": "A2", "RPTOWNERNAME": "Sam Seller", "RPTOWNER_TITLE": "Director"},
    ]
    trans = [
        {"ACCESSION_NUMBER": "A1", "TRANS_CODE": "P", "TRANS_SHARES": "10000",
         "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "A"},   # $50k buy
        {"ACCESSION_NUMBER": "A2", "TRANS_CODE": "S", "TRANS_SHARES": "10000",
         "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "D"},   # sale
        {"ACCESSION_NUMBER": "A3", "TRANS_CODE": "P", "TRANS_SHARES": "10000",
         "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "A"},   # Form 3 issuer
        {"ACCESSION_NUMBER": "A4", "TRANS_CODE": "P", "TRANS_SHARES": "100",
         "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "A"},   # $500 < $25k
        {"ACCESSION_NUMBER": "A5", "TRANS_CODE": "P", "TRANS_SHARES": "10000",
         "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "A"},   # no ticker
    ]
    events = s2.parse_bulk_zip(_make_bulk_zip(subs, owners, trans))
    assert len(events) == 1
    e = events[0]
    assert e["ticker"] == "DEAD" and e["value"] == 50000.0
    assert e["filing_date"] == "2016-03-31" and e["is_ceo_cfo"]


def test_parse_bulk_zip_sums_multiple_buy_lines_per_filing():
    subs = [{"ACCESSION_NUMBER": "A1", "FILING_DATE": "01-FEB-2020",
             "DOCUMENT_TYPE": "4", "ISSUERTRADINGSYMBOL": "XYZ"}]
    owners = [{"ACCESSION_NUMBER": "A1", "RPTOWNERNAME": "Dir", "RPTOWNER_TITLE": "Director"}]
    trans = [
        {"ACCESSION_NUMBER": "A1", "TRANS_CODE": "P", "TRANS_SHARES": "2000",
         "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "A"},   # $10k
        {"ACCESSION_NUMBER": "A1", "TRANS_CODE": "P", "TRANS_SHARES": "4000",
         "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "A"},   # $20k -> total $30k
    ]
    events = s2.parse_bulk_zip(_make_bulk_zip(subs, owners, trans))
    assert len(events) == 1 and events[0]["value"] == 30000.0   # summed over the filing
    assert not events[0]["is_ceo_cfo"]


def test_parse_bulk_zip_drops_placeholder_none_ticker():
    subs = [{"ACCESSION_NUMBER": "A1", "FILING_DATE": "01-FEB-2020",
             "DOCUMENT_TYPE": "4", "ISSUERTRADINGSYMBOL": "NONE"}]   # junk placeholder
    owners = [{"ACCESSION_NUMBER": "A1", "RPTOWNERNAME": "X", "RPTOWNER_TITLE": "Director"}]
    trans = [{"ACCESSION_NUMBER": "A1", "TRANS_CODE": "P", "TRANS_SHARES": "10000",
              "TRANS_PRICEPERSHARE": "5.00", "TRANS_ACQUIRED_DISP_CD": "A"}]
    assert s2.parse_bulk_zip(_make_bulk_zip(subs, owners, trans)) == []   # dropped


def test_attach_cluster_context_counts_distinct_insiders_in_window():
    events = [
        {"ticker": "ABC", "owner": "Alice", "filing_date": "2020-02-01"},
        {"ticker": "ABC", "owner": "Bob", "filing_date": "2020-02-10"},   # within 45d of Alice
        {"ticker": "ABC", "owner": "Carol", "filing_date": "2020-09-01"}, # far away (alone)
        {"ticker": "XYZ", "owner": "Dave", "filing_date": "2020-02-01"},  # different name
    ]
    s2._attach_cluster_context(events)
    by = {(e["ticker"], e["owner"]): e["distinct_recent"] for e in events}
    assert by[("ABC", "Alice")] == 2 and by[("ABC", "Bob")] == 2   # Alice+Bob cluster
    assert by[("ABC", "Carol")] == 1                               # isolated -> not a cluster
    assert by[("XYZ", "Dave")] == 1


def test_price_events_uses_precomputed_cluster_count(monkeypatch):
    # event carries distinct_recent from the full census; price_events must use it
    raw = [{"ticker": "LIVE", "cik": "1", "filing_date": "2020-02-03", "value": 60000,
            "owner": "A", "title": "CEO", "is_ceo_cfo": True, "distinct_recent": 4}]
    prices = {"SPY": _synthetic_prices(), "LIVE": _synthetic_prices(slope=0.001)}
    monkeypatch.setattr(s2.ps, "get_history", lambda tk, years=11: prices.get(tk))
    events, _ = s2.price_events(raw)
    assert events[0].distinct_recent == 4          # from census, not recomputed as 1
