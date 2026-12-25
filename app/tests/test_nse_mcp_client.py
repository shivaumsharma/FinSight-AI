"""
Tests for app/data/nse_mcp_client.py. The client talks real HTTP to a small in-process
MCP server; the tool results are ones recorded from NSE's live servers on 2026-10-06.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.data import nse_mcp_client as nse

QUOTE = {
    "updatedAt": "2026-10-06T05:07:26.924574036Z",
    "stock": {
        "type": "CM", "symbol": "RELIANCE", "series": "EQ", "openPrice": 1188.1, "highPrice": 1206.4, "lowPrice": 1188.1,
        "preClosePrice": 1186.4, "lastTradedPrice": 1206.1, "indicativeClosePrice": 0.0, "change": 19.6, "perChange": 1.65,
        "volume": 3469895, "value": 415.85997596, "fiftyTwoWeekHigh": 1611.8, "fiftyTwoWeekLow": 1160.8,
        "perChange30d": -8.77, "latestTimestamp": "2026-10-06 10:37:26",
    },
}
VOLUME = {
    "symbol": "RELIANCE", "days_analysed": 30, "avg_volume": 12186886, "max_volume": 34871137, "min_volume": 5434871,
    "last_volume": 14254907, "last_vs_avg_pct": 16.97, "volume_spike_days": 1,
    "recent_5_days": [
        {"date": "2026-10-01", "volume": 16771221, "vs_avg_pct": 37.62, "close": 1167.7, "pct_change": -1.63},
        {"date": "2026-10-05", "volume": 14254907, "vs_avg_pct": 16.97, "close": 1186.4, "pct_change": 1.6},
    ],
}
ACTIONS = {
    "symbol": "RELIANCE", "from": "2021-10-06", "to": "2026-10-06", "count": 3,
    "actions": [
        {"exDate": "2024-10-28", "actionType": "BONUS", "purpose": "Bonus 1:1", "adjustmentFactor": 0.5},
        {"exDate": "2025-08-14", "actionType": "DIVIDEND", "purpose": "Dividend - Rs 5.5 Per Share", "adjustmentFactor": 1.0},
        {"exDate": "2026-06-05", "actionType": "DIVIDEND", "purpose": "Dividend - Rs 6 Per Share", "adjustmentFactor": 1.0},
    ],
}


class FakeNSE:
    """Mimics NSE's servers: stateful sessions, JSON for initialize, SSE for everything else."""

    def __init__(self):
        self.tools = {"cm_get_stock_quote": QUOTE, "get_volume_analysis": VOLUME, "get_corporate_actions": ACTIONS}
        self.requests = []  # (method, params)
        self.sessions = set()
        self.status = None  # force every reply to this HTTP status
        self.hold_open = threading.Event()  # set = close the SSE stream straight after the reply
        self.hold_open.set()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _reply(self, status, body=b"", content_type="application/json", **headers):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                self.end_headers()
                self.wfile.write(body)

            def _chunk(self, data):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            def do_POST(self):
                message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((message["method"], message.get("params")))
                if fake.status:
                    return self._reply(fake.status)
                if "text/event-stream" not in self.headers["Accept"]:
                    return self._reply(400)
                if message["method"] == "initialize":
                    session = f"s{len(fake.requests)}"
                    fake.sessions.add(session)
                    body = {"jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": "2025-06-18"}}
                    return self._reply(200, json.dumps(body).encode(), Mcp_Session_Id=session)
                if self.headers.get("Mcp-Session-Id") not in fake.sessions:
                    return self._reply(404)
                if "id" not in message:
                    return self._reply(202)

                result = fake.tools[message["params"]["name"]]
                text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                body = {"jsonrpc": "2.0", "id": message["id"], "result": {"content": [{"type": "text", "text": text}], "isError": False}}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                # A progress message first, and a CRLF split across chunks: both legal, both easy to get wrong.
                self._chunk(b'event: message\r\ndata: {"jsonrpc":"2.0","method":"notifications/message"}\r\n\r\n')
                self._chunk(b"event: message\r")
                self._chunk(b"\ndata: " + json.dumps(body, ensure_ascii=False).encode() + b"\r")
                self._chunk(b"\n\r\n")
                fake.hold_open.wait(5)
                self.wfile.write(b"0\r\n\r\n")

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}/mcp"
        threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def methods(self):
        return [method for method, _ in self.requests]


@pytest.fixture
def fake(monkeypatch):
    server = FakeNSE()
    monkeypatch.delenv("NSE_MCP_ENABLED", raising=False)
    monkeypatch.setattr(nse, "_cache", {})
    monkeypatch.setattr(nse, "_cm_market", nse.MCPServer(server.url))
    monkeypatch.setattr(nse, "_bhavcopy", nse.MCPServer(server.url))
    yield server
    server.hold_open.set()
    server.http.shutdown()
    server.http.server_close()


def test_snapshot_maps_the_recorded_nse_responses(fake):
    assert nse.get_nse_snapshot("reliance.ns") == {
        "available": True,
        "quote": {
            "price": 1206.1, "change": 19.6, "change_pct": 1.65, "change_30d_pct": -8.77, "volume": 3469895,
            "value_crore": 415.85997596, "series": "EQ", "as_of": "2026-10-06T10:37:26+05:30",
        },
        "volume": {
            "days": 30, "average": 12186886, "last": 14254907, "last_vs_average_pct": 16.97, "spike_days": 1,
            "last_date": "2026-10-05",
        },
        "corporate_actions": [
            {"ex_date": "2026-06-05", "type": "DIVIDEND", "purpose": "Dividend - Rs 6 Per Share"},
            {"ex_date": "2025-08-14", "type": "DIVIDEND", "purpose": "Dividend - Rs 5.5 Per Share"},
            {"ex_date": "2024-10-28", "type": "BONUS", "purpose": "Bonus 1:1"},
        ],
    }
    calls = [params for method, params in fake.requests if method == "tools/call"]
    assert calls == [
        {"name": "cm_get_stock_quote", "arguments": {"symbol": "RELIANCE"}},
        {"name": "get_volume_analysis", "arguments": {"symbol": "RELIANCE", "days": 30}},
        {"name": "get_corporate_actions", "arguments": {"symbol": "RELIANCE", "fromDate": "", "toDate": ""}},
    ]


def test_one_handshake_per_server_and_repeat_views_are_cached(fake):
    nse.get_nse_snapshot("RELIANCE.NS")
    assert fake.methods().count("initialize") == 2  # one per server, not one per call
    before = len(fake.requests)
    nse.get_nse_snapshot("RELIANCE.NS")
    assert len(fake.requests) == before


def test_reconnects_when_nse_forgets_the_session(fake):
    server = nse.MCPServer(fake.url)
    server.call_tool("cm_get_stock_quote", {"symbol": "RELIANCE"})
    fake.sessions.clear()
    assert server.call_tool("cm_get_stock_quote", {"symbol": "RELIANCE"}) == QUOTE


def test_returns_as_soon_as_the_reply_arrives_on_a_stream_left_open(fake, monkeypatch):
    monkeypatch.setattr(nse, "CALL_TIMEOUT_SECONDS", 2)
    fake.hold_open.clear()
    assert nse.MCPServer(fake.url).call_tool("cm_get_stock_quote", {"symbol": "RELIANCE"}) == QUOTE


def test_non_ascii_text_survives(fake):
    fake.tools["get_corporate_actions"] = {"actions": [{"exDate": "2026-01-01", "actionType": "OTHER", "purpose": "Dividend – ₹5"}]}
    assert nse.get_nse_snapshot("RELIANCE.NS")["corporate_actions"][0]["purpose"] == "Dividend – ₹5"


@pytest.mark.parametrize("bad", [{"error": "Symbol 'X' not found"}, "not json", {"unexpected": 1}, [], 12.5])
def test_a_tool_error_or_odd_shape_blanks_only_that_section(fake, bad):
    fake.tools["cm_get_stock_quote"] = bad
    snapshot = nse.get_nse_snapshot("RELIANCE.NS")
    assert snapshot["quote"] is None
    assert snapshot["available"] is True
    assert snapshot["volume"]["average"] == 12186886


def test_ampersand_is_escaped_only_for_the_tool_that_needs_it(fake):
    nse.get_nse_snapshot("M&M.NS")
    calls = {p["name"]: p["arguments"]["symbol"] for method, p in fake.requests if method == "tools/call"}
    assert calls == {"cm_get_stock_quote": "M&M", "get_volume_analysis": "M&M", "get_corporate_actions": "M%26M"}


def test_an_unknown_symbol_is_unavailable(fake):
    # What the live servers returned for a made-up symbol: two errors, and an empty (not failed) action list.
    fake.tools["cm_get_stock_quote"] = {"error": "Symbol 'NOTASYMBOL' not found"}
    fake.tools["get_volume_analysis"] = {"error": "Symbol not found: NOTASYMBOL"}
    fake.tools["get_corporate_actions"] = {"symbol": "NOTASYMBOL", "count": 0, "actions": []}
    assert nse.get_nse_snapshot("NOTASYMBOL.NS")["available"] is False


def test_an_outage_is_unavailable_and_is_not_hammered(fake):
    fake.status = 504
    empty = {"available": False, "quote": None, "volume": None, "corporate_actions": None}
    assert nse.get_nse_snapshot("RELIANCE.NS") == empty
    assert nse.get_nse_snapshot("TCS.NS") == empty
    assert len(fake.requests) == 2  # one attempt per server, then the cooldown


def test_calls_resume_after_the_cooldown(fake, monkeypatch):
    monkeypatch.setattr(nse, "COOLDOWN_SECONDS", 0)
    server = nse.MCPServer(fake.url)
    fake.status = 502
    with pytest.raises(nse.NSEMCPError):
        server.call_tool("cm_get_stock_quote", {"symbol": "RELIANCE"})
    fake.status = None
    assert server.call_tool("cm_get_stock_quote", {"symbol": "RELIANCE"}) == QUOTE


@pytest.mark.parametrize("value", ["false", "0", "No"])
def test_can_be_switched_off(fake, monkeypatch, value):
    monkeypatch.setenv("NSE_MCP_ENABLED", value)
    assert nse.get_nse_snapshot("RELIANCE.NS")["available"] is False
    assert fake.requests == []


@pytest.mark.parametrize("ticker, symbol", [
    ("RELIANCE.NS", "RELIANCE"), ("m&m.ns", "M&M"), ("BAJAJ-AUTO.NS", "BAJAJ-AUTO"),
    ("AAPL", None), ("BTC-USD", None), ("RELIANCE.BO", None), (".NS", None), ("A B.NS", None), ("X" * 21 + ".NS", None),
])
def test_only_nse_tickers_are_sent(ticker, symbol):
    assert nse.nse_symbol(ticker) == symbol
