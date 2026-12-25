"""
insider_trades.py

Open-market share purchases and sales by a US company's own insiders (officers,
directors, 10% owners), read from the Form 4s they must file with the SEC.
SEC filings are free to access and reuse; the card credits the SEC as source.

Only transaction codes P (purchase) and S (sale) count. Grants, option
exercises, tax withholding and gifts are also on Form 4, but they are not
someone deciding to buy or sell at the market price. Amended filings (4/A) are
left out, because they repeat the original's trades and would count them twice.

Display only: not fed to the rating engine or to any LLM prompt.
"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree

import requests

from app.core.retry import retry_on_transient_error
from app.data.sec_edgar_client import HEADERS, SECEdgarClient

logger = logging.getLogger(__name__)

WINDOW_DAYS = 90
MAX_FILINGS = 30
SIDES = {"P": "buy", "S": "sell"}
UNAVAILABLE = {"available": False}

_CACHE_TTL_SECONDS = 3600
_FAILURE_TTL_SECONDS = 60
_cache: Dict[str, Tuple[float, dict]] = {}

# The SEC allows 10 requests a second per client; this stays under it across threads.
_MIN_REQUEST_GAP_SECONDS = 0.15
_throttle_lock = threading.Lock()
_next_request_at = 0.0


def _get(url: str) -> requests.Response:
    def _do():
        global _next_request_at
        with _throttle_lock:
            wait = _next_request_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _next_request_at = time.monotonic() + _MIN_REQUEST_GAP_SECONDS
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        return resp

    return retry_on_transient_error(_do)


def _text(node: Optional[ElementTree.Element], path: str) -> str:
    return (node.findtext(path) or "").strip() if node is not None else ""


def _number(node: ElementTree.Element, path: str) -> Optional[float]:
    try:
        return float(_text(node, path))
    except ValueError:
        return None  # a price can be given only as a footnote


def _is_true(value: str) -> bool:
    return value.lower() in ("1", "true")


def _role(owner: ElementTree.Element) -> Optional[str]:
    rel = owner.find("reportingOwnerRelationship")
    title = _text(rel, "officerTitle")
    if _is_true(_text(rel, "isOfficer")):
        return title if title and "remarks" not in title.lower() else "Officer"
    if _is_true(_text(rel, "isDirector")):
        return "Director"
    if _is_true(_text(rel, "isTenPercentOwner")):
        return "10% owner"
    return None


def parse_form4(xml: bytes, cik: str) -> List[dict]:
    """One row per side (buy/sell) and day in the filing: an order filled at many prices is one trade."""
    root = ElementTree.fromstring(xml)
    # A company also files Form 4s about OTHER companies it owns shares in; those are not its insiders' trades.
    if _text(root, "issuer/issuerCik").lstrip("0") != cik.lstrip("0"):
        return []
    owners = root.findall("reportingOwner")
    if not owners:
        return []

    fills: Dict[Tuple[str, str], List[Tuple[float, Optional[float]]]] = {}
    for tx in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        side = SIDES.get(_text(tx, "transactionCoding/transactionCode"))
        shares = _number(tx, "transactionAmounts/transactionShares/value")
        if side and shares:
            day = _text(tx, "transactionDate/value")[:10]
            fills.setdefault((day, side), []).append(
                (shares, _number(tx, "transactionAmounts/transactionPricePerShare/value")))

    trades = []
    for (day, side), rows in fills.items():
        shares = sum(s for s, _ in rows)
        value = sum(s * p for s, p in rows) if all(p for _, p in rows) else None
        trades.append({
            "date": day,
            "side": side,
            "insider": _text(owners[0], "reportingOwnerId/rptOwnerName"),
            "role": _role(owners[0]),
            "other_filers": len(owners) - 1,
            "shares": shares,
            "price": value / shares if value is not None else None,
            "value": value,
            "planned": _is_true(_text(root, "aff10b5One")),
        })
    return trades


@lru_cache(maxsize=4096)  # a filing never changes once made
def _fetch_trades(url: str, cik: str) -> Tuple[dict, ...]:
    return tuple(parse_form4(_get(url).content, cik))


def _total(trades: List[dict], side: str) -> dict:
    values = [t["value"] for t in trades if t["side"] == side]
    return {"trades": len(values), "value": None if None in values else sum(values)}


def _build(ticker: str) -> dict:
    cik = SECEdgarClient().get_cik(ticker)
    if not cik:
        return UNAVAILABLE
    recent = _get(f"https://data.sec.gov/submissions/CIK{str(cik).zfill(10)}.json").json()["filings"]["recent"]
    filings = [
        (filed, accession, document)
        for form, filed, accession, document in zip(
            recent["form"], recent["filingDate"], recent["accessionNumber"], recent["primaryDocument"])
        if form == "4"
    ]
    if not filings:
        return UNAVAILABLE  # e.g. a fund: "no insider trades" would suggest it has insiders who could

    since = (date.today() - timedelta(days=WINDOW_DAYS)).isoformat()
    in_window = sorted((f for f in filings if f[0] >= since), reverse=True)
    if len(in_window) > MAX_FILINGS:
        in_window = in_window[:MAX_FILINGS]
        since = in_window[-1][0]  # say how far back this really goes

    def _read(filing: Tuple[str, str, str]) -> List[dict]:
        _, accession, document = filing
        # primaryDocument is the styled page ("xslF345X05/form4.xml"); the raw XML is the same name without the folder.
        folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
        trades = _fetch_trades(f"{folder}/{document.rsplit('/', 1)[-1]}", str(cik))
        return [{**trade, "filing_url": f"{folder}/{document}"} for trade in trades]

    with ThreadPoolExecutor(max_workers=5) as pool:  # _get still spaces the requests out
        trades = [trade for filing in pool.map(_read, in_window) for trade in filing]
    trades.sort(key=lambda t: t["date"], reverse=True)
    return {
        "available": True,
        "since": since,
        "bought": _total(trades, "buy"),
        "sold": _total(trades, "sell"),
        "trades": trades,
    }


def get_insider_trades(ticker: str) -> dict:
    """Never raises. If any filing can't be read there is no card at all: totals missing a trade would mislead."""
    ticker = ticker.upper()
    cached = _cache.get(ticker)
    if cached and time.time() < cached[0]:
        return cached[1]
    try:
        result, ttl = _build(ticker), _CACHE_TTL_SECONDS
    except Exception as exc:
        logger.warning("insider trades unavailable for %s: %s", ticker, type(exc).__name__)
        result, ttl = UNAVAILABLE, _FAILURE_TTL_SECONDS
    _cache[ticker] = (time.time() + ttl, result)
    return result
