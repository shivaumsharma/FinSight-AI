"""
nse_mcp_client.py

Client for NSE India's official MCP servers (https://www.nseindia.com/nse-mcp),
used by GET /v1/stocks/{ticker}/nse for the NSE card on .NS stock pages:

  cm-market     live cash-market quotes, 1-3 minutes behind the exchange
  nse-bhavcopy  end-of-day history, volume analysis, corporate actions

Speaks MCP's Streamable HTTP transport directly over `requests` (initialize ->
notifications/initialized -> tools/call, JSON or SSE replies) rather than through
the async `mcp` SDK, because everything that would call it here is synchronous.
No key or login is needed.

NSE's terms allow informational/educational use only: no commercial use, and no
training or fine-tuning of AI models on the data. So this data must NOT reach an
LLM prompt (llm_provider.py logs prompts as future training data), app/training/,
or the ratings pipeline. Keep it display-only. NSE_MCP_ENABLED=false turns it off.

Never breaks a page: every failure degrades to None for that one section.
"""

import json
import logging
import os
import re
import threading
import time
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)

CM_MARKET_URL = os.environ.get("NSE_MCP_CM_MARKET_URL") or "https://mcp.nseindia.in/cmmkt/mcp"
BHAVCOPY_URL = os.environ.get("NSE_MCP_BHAVCOPY_URL") or "https://mcp.nseindia.in/bhavcopy/cm/mcp"

PROTOCOL_VERSION = "2025-06-18"
CONNECT_TIMEOUT_SECONDS = 5
CALL_TIMEOUT_SECONDS = 10
# NSE has no published rate limit but stalls clients that send bursts. After a
# transport failure, stop calling that server for a while instead of retrying.
COOLDOWN_SECONDS = 60

# NSE refreshes live quotes every minute; the other two change once a day.
QUOTE_TTL_SECONDS = 60
END_OF_DAY_TTL_SECONDS = 3600
FAILURE_TTL_SECONDS = 60

VOLUME_DAYS = 30
MAX_CORPORATE_ACTIONS = 6

_SYMBOL_RE = re.compile(r"[A-Z0-9&-]{1,20}")


class NSEMCPError(Exception):
    """The server couldn't be reached or broke the protocol."""


class NSEMCPToolError(NSEMCPError):
    """The server answered, but the tool reported an error (e.g. unknown symbol)."""


class _SessionExpired(Exception):
    pass


class MCPServer:
    """One MCP server. Calls are serialised, so a burst of page views never becomes a burst at NSE."""

    def __init__(self, url: str):
        self.url = url
        self._http = requests.Session()
        self._lock = threading.Lock()
        self._session_id: Optional[str] = None
        self._initialized = False
        self._next_id = 0
        self._blocked_until = 0.0

    def call_tool(self, name: str, arguments: dict) -> Any:
        with self._lock:
            if time.monotonic() < self._blocked_until:
                raise NSEMCPError(f"{self.url} failed recently, not retrying yet")
            try:
                result = self._call(name, arguments)
            except (requests.RequestException, NSEMCPError) as exc:
                self._reset()
                self._blocked_until = time.monotonic() + COOLDOWN_SECONDS
                raise NSEMCPError(f"{name} failed: {exc}") from exc
        return _parse_result(name, result)

    def _call(self, name: str, arguments: dict) -> dict:
        params = {"name": name, "arguments": arguments}
        try:
            self._ensure_initialized()
            return self._request("tools/call", params)
        except _SessionExpired:
            self._reset()
        try:
            self._ensure_initialized()
            return self._request("tools/call", params)
        except _SessionExpired as exc:
            raise NSEMCPError("session rejected twice") from exc

    def _reset(self) -> None:
        self._session_id = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "finsight-ai", "version": "1.0.0"},
        })
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}).close()
        self._initialized = True

    def _post(self, message: dict) -> requests.Response:
        headers = {"Accept": "application/json, text/event-stream"}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        if message["method"] != "initialize":
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        resp = self._http.post(
            self.url, json=message, headers=headers, stream=True,
            timeout=(CONNECT_TIMEOUT_SECONDS, CALL_TIMEOUT_SECONDS),
        )
        if resp.status_code == 404 and self._session_id:
            resp.close()
            raise _SessionExpired()
        if not resp.ok:
            resp.close()
            raise NSEMCPError(f"HTTP {resp.status_code}")
        return resp

    def _request(self, method: str, params: dict) -> dict:
        self._next_id += 1
        request_id = self._next_id
        deadline = time.monotonic() + CALL_TIMEOUT_SECONDS
        with self._post({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) as resp:
            if method == "initialize":
                self._session_id = resp.headers.get("Mcp-Session-Id")
            for message in _messages(resp, deadline):
                if not isinstance(message, dict) or message.get("id") != request_id:
                    continue
                if "error" in message:
                    raise NSEMCPError(f"{method}: {message['error']}")
                return message.get("result") or {}
        raise NSEMCPError(f"{method}: no reply")


def _messages(resp: requests.Response, deadline: float):
    """JSON-RPC messages from a JSON or SSE body. An SSE stream may stay open after the
    reply, so it is read as it arrives and the caller stops at the message it wants."""
    try:
        if "text/event-stream" not in resp.headers.get("Content-Type", ""):
            yield json.loads(resp.content)
            return
        data = []
        for line in _lines(resp, deadline):
            if line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
            elif not line and data:
                yield json.loads(b"\n".join(data))
                data = []
    except ValueError as exc:
        raise NSEMCPError("reply was not valid JSON") from exc


def _lines(resp: requests.Response, deadline: float):
    # Not resp.iter_lines(): it reports an extra blank line (an SSE event boundary) when a CRLF straddles two chunks.
    buffer = b""
    for chunk in resp.iter_content(chunk_size=None):
        if time.monotonic() > deadline:
            raise NSEMCPError("timed out reading the reply")
        buffer += chunk
        *lines, buffer = buffer.split(b"\n")
        for line in lines:
            yield line.rstrip(b"\r")


def _parse_result(name: str, result: dict) -> Any:
    """NSE returns one text block holding JSON, and reports most errors as {"error": ...} with isError false."""
    text = "\n".join(c.get("text", "") for c in result.get("content") or [] if c.get("type") == "text")
    try:
        data = json.loads(text)
    except ValueError:
        raise NSEMCPToolError(f"{name}: {text[:200] or 'empty result'}") from None
    if result.get("isError") or (isinstance(data, dict) and data.get("error")):
        raise NSEMCPToolError(f"{name}: {text[:200]}")
    return data


_cm_market = MCPServer(CM_MARKET_URL)
_bhavcopy = MCPServer(BHAVCOPY_URL)

# (tool, symbol) -> (expires_at, value)
_cache: dict = {}


def _fetch(server: MCPServer, tool: str, arguments: dict, build, ttl_seconds: float):
    """build(tool result), cached; None if the call fails or the reply isn't the expected shape."""
    key = (tool, arguments["symbol"])
    cached = _cache.get(key)
    if cached is not None and time.monotonic() < cached[0]:
        return cached[1]
    try:
        value = build(server.call_tool(tool, arguments))
    except (NSEMCPError, KeyError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("NSE MCP %s(%s): %s", tool, arguments["symbol"], exc)
        value, ttl_seconds = None, FAILURE_TTL_SECONDS
    _cache[key] = (time.monotonic() + ttl_seconds, value)
    return value


def _build_quote(data: dict) -> dict:
    stock = data["stock"]
    timestamp = stock.get("latestTimestamp")
    return {
        "price": stock["lastTradedPrice"],
        "change": stock.get("change"),
        "change_pct": stock.get("perChange"),
        "change_30d_pct": stock.get("perChange30d"),
        "volume": stock.get("volume"),
        "value_crore": stock.get("value"),
        "series": stock.get("series"),
        # NSE sends IST wall-clock time with no offset.
        "as_of": timestamp.replace(" ", "T") + "+05:30" if timestamp else None,
    }


def _build_volume(data: dict) -> dict:
    recent = data.get("recent_5_days") or []
    return {
        "days": data["days_analysed"],
        "average": data["avg_volume"],
        "last": data["last_volume"],
        "last_vs_average_pct": data.get("last_vs_avg_pct"),
        "spike_days": data.get("volume_spike_days"),
        "last_date": recent[-1]["date"] if recent else None,
    }


def _build_actions(data: dict) -> list:
    actions = [
        {"ex_date": a["exDate"], "type": a["actionType"], "purpose": a["purpose"]}
        for a in data["actions"]
    ]
    return sorted(actions, key=lambda a: a["ex_date"], reverse=True)[:MAX_CORPORATE_ACTIONS]


def nse_symbol(ticker: str) -> Optional[str]:
    """"RELIANCE.NS" -> "RELIANCE"; None for anything not listed on NSE."""
    symbol, _, suffix = ticker.strip().upper().rpartition(".")
    return symbol if suffix == "NS" and _SYMBOL_RE.fullmatch(symbol) else None


def is_enabled() -> bool:
    return os.environ.get("NSE_MCP_ENABLED", "true").strip().lower() not in ("false", "0", "no")


def get_nse_snapshot(ticker: str) -> dict:
    """{"available", "quote", "volume", "corporate_actions"}. A section NSE couldn't supply is None;
    `available` is False when there is nothing to show (not an NSE ticker, switched off, or NSE is down)."""
    symbol = nse_symbol(ticker)
    if symbol is None or not is_enabled():
        return {"available": False, "quote": None, "volume": None, "corporate_actions": None}

    quote = _fetch(_cm_market, "cm_get_stock_quote", {"symbol": symbol}, _build_quote, QUOTE_TTL_SECONDS)
    volume = _fetch(
        _bhavcopy, "get_volume_analysis", {"symbol": symbol, "days": VOLUME_DAYS}, _build_volume, END_OF_DAY_TTL_SECONDS,
    )
    # Empty dates mean NSE's default window, the last five years. This one tool doesn't escape "&" itself and
    # answers "no actions" for M&M, J&KBANK, ... unless it arrives already escaped (checked live 2026-12-25).
    actions = _fetch(
        _bhavcopy, "get_corporate_actions", {"symbol": symbol.replace("&", "%26"), "fromDate": "", "toDate": ""},
        _build_actions, END_OF_DAY_TTL_SECONDS,
    )
    return {
        # Truthiness, not `is not None`: for an unknown symbol NSE returns an empty list of actions, not an error.
        "available": any((quote, volume, actions)),
        "quote": quote, "volume": volume, "corporate_actions": actions,
    }
