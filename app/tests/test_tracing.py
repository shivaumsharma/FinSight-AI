"""Unit tests for app/core/tracing.py and scripts/trace_summary.py. No network or models."""

import json
import threading

import model_stubs  # noqa: F401
import pytest
import requests

from app.agents import research_agent as ra
from app.agents.agent_constants import TRAILING_TOOLS, NoCompanyDetectedError
from app.agents.langgraph_agent import EVIDENCE_TOOLS, LangGraphResearchAgent
from app.agents import langgraph_agent as lga
from app.core import tracing
from app.core.llm_provider import HostedProvider, LLMProviderError
from scripts.trace_summary import load_reports, summarize_reports

GROQ = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-120b"


@pytest.fixture(autouse=True)
def _no_price_override(monkeypatch):
    for name in ("LLM_MODEL", "LLM_PRICE_INPUT_PER_MTOK", "LLM_PRICE_OUTPUT_PER_MTOK"):
        monkeypatch.delenv(name, raising=False)


def _rows():
    return [json.loads(line) for path in tracing.TRACE_DIR.glob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()]


def _usage(prompt=1000, completion=100, **extra):
    return {"prompt_tokens": prompt, "completion_tokens": completion, **extra}


# ---------------------------------------------------------------- cost

def test_cost_uses_the_listed_price():
    assert tracing.cost_usd(_usage(1_000_000, 1_000_000), MODEL, GROQ) == pytest.approx(0.33 + 0.71)


def test_cost_discounts_cached_prompt_tokens():
    usage = _usage(1_000_000, 0, prompt_tokens_details={"cached_tokens": 1_000_000})
    assert tracing.cost_usd(usage, MODEL, GROQ) == pytest.approx(0.17)


def test_unlisted_model_or_host_is_unknown_not_free():
    assert tracing.cost_usd(_usage(), "some/new-model", GROQ) is None
    assert tracing.cost_usd(_usage(), MODEL, "https://openrouter.ai/api/v1") is None


def test_local_inference_has_no_api_cost():
    assert tracing.cost_usd(_usage(), "local-llama") == 0
    assert tracing.cost_usd(_usage(), "qwen2.5:7b", "http://localhost:11434/v1") == 0


def test_env_prices_apply_only_to_the_configured_model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "mine")
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_MTOK", "2")
    monkeypatch.setenv("LLM_PRICE_OUTPUT_PER_MTOK", "4")
    assert tracing.cost_usd(_usage(1_000_000, 1_000_000), "mine", "https://x.example/v1") == 6
    assert tracing.cost_usd(_usage(), "other", "https://x.example/v1") is None
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_MTOK", "not a number")
    assert tracing.cost_usd(_usage(), "mine", "https://x.example/v1") is None


# ---------------------------------------------------------------- traces

def _llm(usage, model=MODEL, base_url=GROQ):
    with tracing.llm_call(model, base_url) as call:
        call.record_usage(usage)


def test_report_totals_and_steps():
    with tracing.report("hand_rolled") as trace:
        trace.set_ticker("AAPL")
        with tracing.step("planner"):
            _llm(_usage(200, 10))
        with tracing.step("report_tool"):
            _llm(_usage(3000, 700))
            _llm(_usage(100, 50))
        with tracing.step("evaluation_tool"):
            pass

    [row] = _rows()
    assert trace.summary == row
    assert (row["ticker"], row["ok"], row["models"]) == ("AAPL", True, [MODEL])
    assert (row["llm_calls"], row["input_tokens"], row["output_tokens"]) == (3, 3300, 760)
    assert row["cost_usd"] == pytest.approx((3300 * 0.33 + 760 * 0.71) / 1e6)
    assert [(s["name"], s["llm_calls"], s["input_tokens"]) for s in row["steps"]] == [
        ("planner", 1, 200), ("report_tool", 2, 3100), ("evaluation_tool", 0, 0)]


def test_one_unpriced_call_makes_the_report_cost_unknown():
    with tracing.report("x") as trace:
        _llm(_usage())
        _llm(_usage(), model="unlisted")
    assert trace.summary["cost_usd"] is None
    assert trace.summary["input_tokens"] == 2000


def test_failed_step_is_marked_and_the_report_still_counts():
    with tracing.report("x") as trace:
        with pytest.raises(RuntimeError):
            with tracing.step("rag_tool"):
                raise RuntimeError("boom")
    assert trace.summary["ok"] is True
    assert trace.summary["steps"][0]["ok"] is False


def test_failed_report_is_written_and_leaves_nothing_in_memory():
    with pytest.raises(RuntimeError):
        with tracing.report("x"):
            raise RuntimeError("boom")
    assert _rows()[0]["ok"] is False
    assert not tracing._writer._open and not tracing._writer._summaries


def test_concurrent_reports_do_not_mix():
    summaries = {}
    barrier = threading.Barrier(4)

    def run(n):
        with tracing.report("x") as trace:
            barrier.wait()
            with tracing.step("planner"):
                _llm(_usage(n, n))
            barrier.wait()
        summaries[n] = trace.summary

    threads = [threading.Thread(target=run, args=(n,)) for n in (1, 2, 3, 4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert {n: s["input_tokens"] for n, s in summaries.items()} == {1: 1, 2: 2, 3: 3, 4: 4}
    assert len(_rows()) == 4


def test_llm_call_outside_a_report_is_its_own_trace():
    _llm(_usage())
    assert _rows()[0]["name"] == "llm.generate"
    assert load_reports(tracing.TRACE_DIR) == []


def test_unwritable_trace_directory_does_not_break_the_report(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    monkeypatch.setattr(tracing, "TRACE_DIR", blocker / "traces")
    with tracing.report("x") as trace:
        _llm(_usage())
    assert trace.summary["llm_calls"] == 1


def test_tracing_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "false")
    monkeypatch.setattr(tracing, "_tracer", tracing._build_provider().get_tracer("test"))
    with tracing.report("x") as trace:
        _llm(_usage())
    assert trace.summary is None
    assert _rows() == []


# ---------------------------------------------------------------- instrumented code

class _Response:
    headers = {}

    def __init__(self, status, usage=None):
        self.status_code, self._usage, self.text = status, usage, "error"

    def json(self):
        return {"choices": [{"message": {"content": "secret answer"}}], "usage": self._usage}


def test_hosted_provider_records_usage_once_across_retries(monkeypatch):
    replies = iter([_Response(429), _Response(200, _usage(50, 5))])
    monkeypatch.setattr(requests, "post", lambda *a, **k: next(replies))
    monkeypatch.setattr("app.core.llm_provider.time.sleep", lambda s: None)
    provider = HostedProvider(GROQ, "key", MODEL)
    with tracing.report("x") as trace:
        assert provider.generate("secret prompt") == "secret answer"
    assert (trace.summary["llm_calls"], trace.summary["input_tokens"]) == (1, 50)
    assert "secret" not in json.dumps(_rows())


def test_hosted_provider_failure_is_traced_and_still_raised(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Response(401))
    with tracing.report("x") as trace:
        with pytest.raises(LLMProviderError):
            HostedProvider(GROQ, "key", MODEL).generate("p")
    assert (trace.summary["llm_calls"], trace.summary["input_tokens"], trace.summary["cost_usd"]) == (1, 0, 0)


class _Tool:
    def __init__(self, name):
        self.name = name

    def run(self, context):
        if self.name == "rag_tool":
            raise RuntimeError("no filing")
        context.record_tool(self.name)


class _Planner:
    def create_plan(self, question):
        return ["market_data_tool", "rag_tool"]


def _agents():
    tools = {name: _Tool(name) for name in EVIDENCE_TOOLS + TRAILING_TOOLS}
    hand_rolled = ra.ResearchAgent.__new__(ra.ResearchAgent)
    hand_rolled.planner, hand_rolled.registry = _Planner(), tools
    return {"hand_rolled": hand_rolled, "langgraph": LangGraphResearchAgent(tools=tools, planner=_Planner())}


@pytest.mark.parametrize("name", ["hand_rolled", "langgraph"])
def test_both_orchestrators_trace_every_step(name, monkeypatch):
    monkeypatch.setattr(ra, "resolve_companies", lambda q: ["AAPL"])
    monkeypatch.setattr(lga, "resolve_companies", lambda q: ["AAPL"])
    stats = _agents()[name].run("Should I buy Apple?").metadata["run_stats"]
    assert stats["ticker"] == "AAPL"
    assert [s["name"] for s in stats["steps"]] == [
        "resolve_company", "planner", "market_data_tool", "rag_tool", *TRAILING_TOOLS]
    assert [s["name"] for s in stats["steps"] if not s["ok"]] == ["rag_tool"]


@pytest.mark.parametrize("name", ["hand_rolled", "langgraph"])
def test_no_company_error_still_reaches_the_caller(name, monkeypatch):
    monkeypatch.setattr(ra, "resolve_companies", lambda q: [])
    monkeypatch.setattr(lga, "resolve_companies", lambda q: [])
    with pytest.raises(NoCompanyDetectedError):
        _agents()[name].run("hello")


# ---------------------------------------------------------------- summary script

def _report(latency, cost, ok=True):
    totals = {"latency_seconds": latency, "llm_calls": 2, "input_tokens": 100, "output_tokens": 10, "cost_usd": cost}
    return {"name": "report", "ok": ok, "models": ["m"], **totals, "steps": [{"name": "planner", "ok": True, **totals}]}


def test_summary_skips_failed_reports_other_traces_and_broken_lines(tmp_path):
    rows = [_report(10, 0.01), _report(30, 0.03), _report(999, 9, ok=False), {"name": "llm.generate", "ok": True}]
    (tmp_path / "traces_2026-01-01.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + '\n{"name": "rep')
    result = summarize_reports(load_reports(tmp_path))
    assert (result["reports"], result["latency_seconds"]) == (2, 20)
    assert result["cost_usd"] == pytest.approx(0.02)
    assert result["steps"]["planner"]["runs"] == 2


def test_summary_of_unknown_cost_stays_unknown_and_empty_is_none():
    assert summarize_reports([_report(1, 0.01), _report(1, None)])["cost_usd"] is None
    assert summarize_reports([]) is None
