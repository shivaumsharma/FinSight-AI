"""How company_resolver.py copes when NSE's company list can't be fetched. No network, unlike test_company_resolver.py."""

import json
import os
import time

import pytest
import requests

from app.core import company_resolver as cr

GOOD = {"tickers": ["TCS.NS"], "title_to_ticker": {"Tata Consultancy Services Limited": "TCS.NS"}}


@pytest.fixture
def nse(tmp_path, monkeypatch):
    """nse.reply is what NSE returns (an exception is raised); nse.calls counts the fetches."""
    class Nse:
        reply = GOOD
        calls = 0

        def fetch(self):
            self.calls += 1
            if isinstance(self.reply, Exception):
                raise self.reply
            return json.loads(json.dumps(self.reply))

        def restart(self):
            monkeypatch.setattr(cr, "_nse_index", None)
            monkeypatch.setattr(cr, "_nse_retry_at", 0.0)

    fake = Nse()
    fake.restart()
    monkeypatch.setattr(cr, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(cr, "NSE_INDEX_CACHE", tmp_path / "nse.json")
    monkeypatch.setattr(cr, "_fetch_nse_index", fake.fetch)
    return fake


def test_an_outage_is_not_remembered_after_a_restart(nse):
    nse.reply = requests.ConnectionError("down")
    assert cr._load_nse_index()["tickers"] == set()
    nse.reply = GOOD
    nse.restart()
    assert cr._load_nse_index()["tickers"] == {"TCS.NS"}


def test_an_outage_is_retried_later_but_not_on_every_question(nse, monkeypatch):
    nse.reply = requests.ConnectionError("down")
    cr._load_nse_index()
    nse.reply = GOOD
    assert cr._load_nse_index()["tickers"] == set()
    assert nse.calls == 1
    monkeypatch.setattr(cr, "_nse_retry_at", time.time() - 1)
    assert cr._load_nse_index()["tickers"] == {"TCS.NS"}


def test_an_old_list_is_used_while_nse_is_down(nse):
    cr._load_nse_index()
    os.utime(cr.NSE_INDEX_CACHE, (0, 0))
    nse.restart()
    nse.reply = requests.ConnectionError("down")
    assert cr._load_nse_index()["tickers"] == {"TCS.NS"}


def test_an_empty_list_saved_by_an_older_version_is_replaced(nse):
    cr.NSE_INDEX_CACHE.write_text(json.dumps({"tickers": [], "title_to_ticker": {}}))
    assert cr._load_nse_index()["tickers"] == {"TCS.NS"}


def test_a_good_list_is_fetched_once(nse):
    cr._load_nse_index()
    nse.restart()
    cr._load_nse_index()
    assert nse.calls == 1
