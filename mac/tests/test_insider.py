"""Tests for insider_signal.py — Form 4 parsing + open-market-buy scoring.
Pure/injected (no network)."""

import insider_signal as ins


# minimal real-shaped Form 4 XML with one open-market purchase ('P', acquired)
FORM4_BUY = """<?xml version="1.0"?>
<ownershipDocument>
  <issuer><issuerTradingSymbol>XYZ</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>0</isDirector><isOfficer>1</isOfficer>
      <officerTitle>Chief Executive Officer</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable><nonDerivativeTransaction>
    <transactionDate><value>2026-05-01</value></transactionDate>
    <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
    <transactionAmounts>
      <transactionShares><value>10000</value></transactionShares>
      <transactionPricePerShare><value>20.00</value></transactionPricePerShare>
      <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
    </transactionAmounts>
  </nonDerivativeTransaction></nonDerivativeTable>
</ownershipDocument>"""


def test_parse_form4_extracts_buy():
    txns = ins.parse_form4(FORM4_BUY.encode())
    assert len(txns) == 1
    t = txns[0]
    assert t.owner == "Doe Jane" and t.is_officer and "Chief Executive" in t.title
    assert t.code == "P" and t.acquired and t.open_market_buy
    assert t.shares == 10000 and t.price == 20.0 and t.value == 200000


def test_parse_form4_bad_xml_is_empty():
    assert ins.parse_form4(b"not xml") == []


def _txn(code, ad, shares, price, owner="X", title="", director=False,
         officer=False, ten=False, date="2026-05-01"):
    return ins.InsiderTxn(owner=owner, title=title, is_director=director,
                          is_officer=officer, is_ten_pct=ten, code=code,
                          acquired=(ad == "A"), shares=shares, price=price,
                          value=shares * price, date=date,
                          open_market_buy=(code == "P" and ad == "A"))


def test_score_ignores_grants_sales_and_tiny_buys():
    txns = [_txn("A", "A", 100000, 20),     # grant, not a buy
            _txn("S", "D", 50000, 20),      # sale
            _txn("M", "A", 10000, 20),      # option exercise
            _txn("P", "A", 100, 20)]        # open-market buy but only $2k (tiny)
    s = ins.score_insider(txns, "X")
    assert s.open_market_buys == 0 and s.score == 0 and s.data_quality == "empty"


def test_score_rewards_open_market_buy():
    s = ins.score_insider([_txn("P", "A", 10000, 30, owner="CEO",
                                title="Chief Executive Officer", officer=True)], "X")
    assert s.open_market_buys == 1 and s.score > 0 and s.data_quality == "ok"
    assert "Chief Executive" in s.most_senior_buyer


def test_cluster_flag_requires_two_distinct_buyers():
    one = ins.score_insider([_txn("P", "A", 10000, 30, owner="A", date="2026-05-01"),
                             _txn("P", "A", 10000, 30, owner="A", date="2026-05-10")], "X")
    assert not one.cluster                       # same buyer twice != cluster
    two = ins.score_insider([_txn("P", "A", 10000, 30, owner="A", date="2026-05-01"),
                             _txn("P", "A", 10000, 30, owner="B", date="2026-05-10")], "X")
    assert two.cluster and two.distinct_buyers == 2


def test_cluster_scores_higher_than_single():
    single = ins.score_insider([_txn("P", "A", 10000, 30, owner="A")], "X").score
    cluster = ins.score_insider([_txn("P", "A", 10000, 30, owner="A", date="2026-05-01"),
                                 _txn("P", "A", 10000, 30, owner="B", date="2026-05-05")], "X").score
    assert cluster > single


def test_ceo_outranks_director_seniority():
    ceo = ins._seniority(_txn("P", "A", 1, 1, title="Chief Executive Officer", officer=True))
    director = ins._seniority(_txn("P", "A", 1, 1, director=True))
    assert ceo > director


def test_empty_txns_is_unavailable():
    s = ins.score_insider([], "X")
    assert s.data_quality == "unavailable" and s.score == 0
