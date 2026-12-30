"""Shared test configuration."""

import pytest


@pytest.fixture(autouse=True)
def _hermetic_fundamentals_source(monkeypatch):
    """MarketDataLoader's default FUNDAMENTALS_SOURCE=auto falls back to LIVE SEC EDGAR when a (mocked) yfinance
    statement is empty or raises, which would make unrelated unit tests network-dependent and slow. Tests default to
    yfinance-only; the EDGAR fallback tests (test_edgar_fundamentals.py) set the variable explicitly."""
    monkeypatch.setenv("FUNDAMENTALS_SOURCE", "yfinance")


@pytest.fixture(autouse=True)
def _traces_go_to_tmp(tmp_path, monkeypatch):
    """Stubbed runs must not land in the real DATA_DIR/traces, where they would skew the README averages."""
    from app.core import tracing
    monkeypatch.setattr(tracing, "TRACE_DIR", tmp_path / "traces")


# Titles as the SEC and NSE publish them.
_US_COMPANIES = {
    "Apple Inc.": "AAPL", "MICROSOFT CORP": "MSFT", "NVIDIA CORP": "NVDA", "AMAZON COM INC": "AMZN",
    "Alphabet Inc.": "GOOGL", "Meta Platforms, Inc.": "META", "Tesla, Inc.": "TSLA", "JPMORGAN CHASE & CO": "JPM",
}
_NSE_COMPANIES = {
    "Reliance Industries Limited": "RELIANCE.NS", "Tata Consultancy Services Limited": "TCS.NS",
    "Tata Steel Limited": "TATASTEEL.NS", "Bajaj Finance Limited": "BAJFINANCE.NS",
    "Bajaj Finserv Limited": "BAJAJFINSV.NS", "Bajaj Auto Limited": "BAJAJ-AUTO.NS",
}


@pytest.fixture(autouse=True)
def _fixed_company_lists(request, monkeypatch):
    """Company lookup normally downloads the SEC's and NSE's full lists. The SEC refuses requests without a contact
    address, so tests use a short fixed list instead. test_company_resolver.py is about the live lists and keeps them."""
    if request.path.name == "test_company_resolver.py":
        return
    from app.core import company_resolver

    for name, companies in (("_index", _US_COMPANIES), ("_nse_index", _NSE_COMPANIES)):
        monkeypatch.setattr(company_resolver, name,
                            {"tickers": set(companies.values()), "title_to_ticker": dict(companies)})
