"""insider_trades.py against Form 4 XML in the SEC's ownershipDocument format, with no network."""

from datetime import date, timedelta

import pytest
import requests

from app.data import insider_trades as it

CIK = "0000320193"
OFFICER = "<isOfficer>1</isOfficer><officerTitle>Chief Executive Officer</officerTitle>"


def tx(code, shares, price, day="2026-12-01"):
    price_xml = f"<value>{price}</value>" if price is not None else '<footnoteId id="F1"/>'
    return f"""<nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>{day}</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>{code}</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>{shares}</value></transactionShares>
        <transactionPricePerShare>{price_xml}</transactionPricePerShare></transactionAmounts>
    </nonDerivativeTransaction>"""


def form4(*transactions, relationship=OFFICER, issuer=CIK, planned="0", extra_owner=""):
    return f"""<?xml version="1.0"?><ownershipDocument>
    <documentType>4</documentType>
    <issuer><issuerCik>{issuer}</issuerCik><issuerTradingSymbol>AAPL</issuerTradingSymbol></issuer>
    <reportingOwner><reportingOwnerId><rptOwnerName>DOE JANE Q</rptOwnerName></reportingOwnerId>
      <reportingOwnerRelationship>{relationship}</reportingOwnerRelationship></reportingOwner>{extra_owner}
    <aff10b5One>{planned}</aff10b5One>
    <nonDerivativeTable>{''.join(transactions)}</nonDerivativeTable></ownershipDocument>""".encode()


def test_an_order_filled_at_several_prices_is_one_trade():
    [trade] = it.parse_form4(form4(tx("S", 100, 10), tx("S", 300, 20), planned="true"), CIK)
    assert trade == {
        "date": "2026-12-01", "side": "sell", "insider": "DOE JANE Q", "role": "Chief Executive Officer",
        "other_filers": 0, "shares": 400, "price": 17.5, "value": 7000, "planned": True,
    }


def test_buys_sells_and_days_stay_separate():
    trades = it.parse_form4(form4(tx("P", 1, 5), tx("S", 2, 5), tx("S", 3, 5, "2026-12-02")), CIK)
    assert [(t["date"], t["side"], t["shares"]) for t in trades] == [
        ("2026-12-01", "buy", 1), ("2026-12-01", "sell", 2), ("2026-12-02", "sell", 3)]


@pytest.mark.parametrize("code", ["A", "M", "F", "G"])
def test_grants_exercises_tax_and_gifts_are_not_trades(code):
    assert it.parse_form4(form4(tx(code, 100, 10)), CIK) == []


def test_a_filing_about_another_company_is_ignored():
    assert it.parse_form4(form4(tx("S", 100, 10), issuer="0000001750"), CIK) == []


def test_a_price_given_only_as_a_footnote_leaves_the_value_unknown():
    [trade] = it.parse_form4(form4(tx("S", 100, 10), tx("S", 50, None)), CIK)
    assert (trade["shares"], trade["price"], trade["value"]) == (150, None, None)


@pytest.mark.parametrize("relationship, role", [
    ("<isDirector>true</isDirector>", "Director"),
    ("<isTenPercentOwner>1</isTenPercentOwner>", "10% owner"),
    ("<isDirector>1</isDirector><isOfficer>1</isOfficer><officerTitle>CFO</officerTitle>", "CFO"),
    ("<isOfficer>1</isOfficer><officerTitle>See Remarks</officerTitle>", "Officer"),
    ("<isOther>1</isOther>", None),
])
def test_roles(relationship, role):
    assert it.parse_form4(form4(tx("P", 1, 1), relationship=relationship), CIK)[0]["role"] == role


def test_joint_filers_are_counted():
    other = "<reportingOwner><reportingOwnerId><rptOwnerName>FUND LP</rptOwnerName></reportingOwnerId></reportingOwner>"
    assert it.parse_form4(form4(tx("P", 1, 1), extra_owner=other), CIK)[0]["other_filers"] == 1


# ---------------------------------------------------------------- get_insider_trades

class _Resp:
    def __init__(self, body):
        self.content = body

    def json(self):
        return self.content


def _days_ago(n):
    return (date.today() - timedelta(days=n)).isoformat()


@pytest.fixture
def sec(monkeypatch):
    """sec(filings) serves [(form, filed, xml)] as the SEC would and returns the list of URLs asked for."""
    monkeypatch.setattr(it, "_cache", {})
    it._fetch_trades.cache_clear()
    monkeypatch.setattr(it.SECEdgarClient, "__init__", lambda self: None)
    monkeypatch.setattr(it.SECEdgarClient, "get_cik", lambda self, ticker: CIK)

    def serve(filings):
        urls = []

        def fake_get(url):
            urls.append(url)
            if "submissions" in url:
                return _Resp({"filings": {"recent": {
                    "form": [f[0] for f in filings],
                    "filingDate": [f[1] for f in filings],
                    "accessionNumber": [f"0000320193-26-{i:06d}" for i in range(len(filings))],
                    "primaryDocument": ["xslF345X05/form4.xml" for _ in filings],
                }}})
            body = filings[int(url.split("/")[-2][-6:])][2]
            if isinstance(body, Exception):
                raise body
            return _Resp(body)

        monkeypatch.setattr(it, "_get", fake_get)
        return urls

    return serve


def test_snapshot_totals_order_window_and_links(sec):
    urls = sec([
        ("4", _days_ago(2), form4(tx("P", 10, 5, _days_ago(4)))),
        ("4", _days_ago(1), form4(tx("S", 100, 10, _days_ago(3)))),
        ("4/A", _days_ago(1), form4(tx("S", 100, 10, _days_ago(3)))),
        ("10-K", _days_ago(1), b""),
        ("4", _days_ago(it.WINDOW_DAYS + 5), form4(tx("S", 999, 10))),
    ])
    result = it.get_insider_trades("aapl")
    assert result["available"] is True
    assert result["since"] == _days_ago(it.WINDOW_DAYS)
    assert result["bought"] == {"trades": 1, "value": 50}
    assert result["sold"] == {"trades": 1, "value": 1000}
    assert [t["side"] for t in result["trades"]] == ["sell", "buy"]
    folder = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001"
    assert f"{folder}/form4.xml" in urls  # the raw XML
    assert result["trades"][0]["filing_url"] == f"{folder}/xslF345X05/form4.xml"  # the readable page
    assert len(urls) == 3
    it.get_insider_trades("AAPL")
    assert len(urls) == 3  # cached


def test_a_busy_company_says_how_far_back_the_list_goes(sec):
    sec([("4", _days_ago(i), form4(tx("S", 1, 1))) for i in range(it.MAX_FILINGS + 10)])
    result = it.get_insider_trades("AAPL")
    assert len(result["trades"]) == it.MAX_FILINGS
    assert result["since"] == _days_ago(it.MAX_FILINGS - 1)


def test_a_total_with_an_unknown_price_is_unknown(sec):
    sec([("4", _days_ago(1), form4(tx("S", 1, None))), ("4", _days_ago(1), form4(tx("S", 1, 1)))])
    assert it.get_insider_trades("AAPL")["sold"] == {"trades": 2, "value": None}


def test_no_trades_is_an_answer_but_no_filings_at_all_is_not(sec):
    sec([("4", _days_ago(1), form4(tx("A", 1, 0)))])
    assert it.get_insider_trades("AAPL")["trades"] == []
    sec([("10-K", _days_ago(1), b"")])
    assert it.get_insider_trades("SPY") == {"available": False}


def test_one_unreadable_filing_hides_the_card_and_is_retried_soon(sec):
    sec([("4", _days_ago(1), form4(tx("S", 1, 1))), ("4", _days_ago(2), requests.ConnectionError("down"))])
    before = it.time.time()
    assert it.get_insider_trades("AAPL") == {"available": False}
    assert it._cache["AAPL"][0] - before < it._CACHE_TTL_SECONDS / 2


def test_a_ticker_the_sec_does_not_know(sec, monkeypatch):
    urls = sec([])
    monkeypatch.setattr(it.SECEdgarClient, "get_cik", lambda self, ticker: None)
    assert it.get_insider_trades("RELIANCE.NS") == {"available": False}
    assert urls == []


def test_requests_are_spaced_out(monkeypatch):
    slept = []
    monkeypatch.setattr(it, "_next_request_at", 0.0)
    monkeypatch.setattr(it.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(it.time, "sleep", slept.append)
    monkeypatch.setattr(it.requests, "get", lambda *a, **k: type("R", (), {"raise_for_status": lambda self: None})())
    it._get("https://www.sec.gov/a")
    it._get("https://www.sec.gov/b")
    assert slept == [pytest.approx(it._MIN_REQUEST_GAP_SECONDS)]
