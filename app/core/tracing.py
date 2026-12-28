"""
tracing.py

OpenTelemetry tracing for report runs: one "report" span per run, one child span per agent step, and one
span per LLM call with its tokens and cost.

Each finished trace is written as one JSON line to DATA_DIR/traces/ (scripts/trace_summary.py averages
them). Set OTEL_EXPORTER_OTLP_ENDPOINT to also send spans to Jaeger or any other OTLP (gRPC) collector.
TRACING_ENABLED=false turns both off.

Spans carry ids, names, timings, tokens and cost, never prompt or response text. Tracing must not break a
report: writing and exporting swallow their own errors.
"""

import json
import logging
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional
from urllib.parse import urlparse

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.trace import StatusCode

from app.core.paths import DATA_DIR

logger = logging.getLogger(__name__)

TRACE_DIR = DATA_DIR / "traces"

# USD per million tokens: (input, cached input, output), keyed by API host because the same open model costs
# different amounts at different providers. Source: console.groq.com/docs/model/openai/gpt-oss-120b, 2026-12-28.
# Anything not listed has an unknown cost (None), never zero; set LLM_PRICE_*_PER_MTOK to price it.
PRICES = {
    ("api.groq.com", "openai/gpt-oss-120b"): (0.33, 0.17, 0.71),
}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def _enabled() -> bool:
    return os.environ.get("TRACING_ENABLED", "true").strip().lower() not in ("false", "0", "no")


def _price(base_url: Optional[str], model: str):
    """(input, cached input, output) price, or None if unknown. No base_url means on-box inference."""
    if model == os.environ.get("LLM_MODEL"):
        try:
            price_in = float(os.environ["LLM_PRICE_INPUT_PER_MTOK"])
            return price_in, price_in, float(os.environ["LLM_PRICE_OUTPUT_PER_MTOK"])
        except (KeyError, ValueError):
            pass
    host = urlparse(base_url).hostname if base_url else None
    if base_url is None or host in _LOCAL_HOSTS:
        return 0.0, 0.0, 0.0
    return PRICES.get((host, model))


def cost_usd(usage: dict, model: str, base_url: Optional[str] = None) -> Optional[float]:
    price = _price(base_url, model)
    if price is None:
        return None
    prompt = usage.get("prompt_tokens") or 0
    cached = min((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, prompt)
    completion = usage.get("completion_tokens") or 0
    return ((prompt - cached) * price[0] + cached * price[1] + completion * price[2]) / 1_000_000


def _is_llm(span: ReadableSpan) -> bool:
    return "gen_ai.request.model" in span.attributes


def _totals(llm_spans: List[ReadableSpan]) -> dict:
    # A call that failed before the provider reported usage has no cost attribute and cost nothing we can see.
    billed = [s.attributes for s in llm_spans if "gen_ai.usage.input_tokens" in s.attributes]
    known = all("finsight.cost_usd" in a for a in billed)
    return {
        "llm_calls": len(llm_spans),
        "input_tokens": sum(a["gen_ai.usage.input_tokens"] for a in billed),
        "output_tokens": sum(a["gen_ai.usage.output_tokens"] for a in billed),
        "cost_usd": round(sum(a["finsight.cost_usd"] for a in billed), 8) if known else None,
    }


def _seconds(span: ReadableSpan) -> float:
    return round((span.end_time - span.start_time) / 1e9, 3)


def summarize(root: ReadableSpan, spans: List[ReadableSpan]) -> dict:
    """One finished trace as a plain dict: totals plus a row per agent step."""
    llm = [s for s in spans if _is_llm(s)]
    steps = [s for s in spans if s.parent and s.parent.span_id == root.context.span_id and not _is_llm(s)]
    return {
        "trace_id": format(root.context.trace_id, "032x"),
        "timestamp": datetime.fromtimestamp(root.start_time / 1e9, timezone.utc).isoformat(),
        "name": root.name,
        "ticker": root.attributes.get("finsight.ticker"),
        "ok": root.status.status_code is not StatusCode.ERROR,
        "latency_seconds": _seconds(root),
        "models": sorted({s.attributes["gen_ai.request.model"] for s in llm}),
        **_totals(llm),
        "steps": [
            {
                "name": s.name,
                "ok": s.status.status_code is not StatusCode.ERROR,
                "latency_seconds": _seconds(s),
                **_totals([c for c in llm if c.parent and c.parent.span_id == s.context.span_id]),
            }
            for s in sorted(steps, key=lambda s: s.start_time)
        ],
    }


class _TraceFileWriter(SpanProcessor):
    """Collects a trace's spans and writes one summary line when its root span ends."""

    def __init__(self):
        self._lock = threading.Lock()
        self._open: Dict[int, List[ReadableSpan]] = {}
        self._summaries: Dict[int, dict] = {}

    def on_start(self, span, parent_context=None):
        if span.parent is None:
            with self._lock:
                self._open[span.context.trace_id] = []

    def on_end(self, span):
        trace_id = span.context.trace_id
        with self._lock:
            if trace_id not in self._open:
                return  # outlived its report; keeping it would leak
            self._open[trace_id].append(span)
            if span.parent is not None:
                return
            spans = self._open.pop(trace_id)
        try:
            summary = summarize(span, spans)
            if span.name == "report":
                with self._lock:
                    self._summaries[trace_id] = summary
            TRACE_DIR.mkdir(parents=True, exist_ok=True)
            line = json.dumps(summary, ensure_ascii=False) + "\n"
            with self._lock, open(TRACE_DIR / f"traces_{summary['timestamp'][:10]}.jsonl", "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:
            logger.warning(f"[tracing] could not write trace (non-fatal): {e}")

    def take_summary(self, trace_id: int) -> Optional[dict]:
        with self._lock:
            return self._summaries.pop(trace_id, None)


_writer = _TraceFileWriter()


def _build_provider() -> TracerProvider:
    # Kept private rather than set as the global provider, which ChromaDB's own telemetry may also set.
    provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "finsight-api")}))
    if not _enabled():
        return provider
    provider.add_span_processor(_writer)
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        except Exception as e:
            logger.warning(f"[tracing] OTLP export disabled: {e}")
    return provider


_tracer = _build_provider().get_tracer("finsight")


class ReportTrace:
    summary: Optional[dict] = None  # filled in when the report ends; stays None if tracing is off

    def __init__(self, span):
        self._span = span

    def set_ticker(self, ticker: str) -> None:
        self._span.set_attribute("finsight.ticker", ticker)


@contextmanager
def report(orchestrator: str) -> Iterator[ReportTrace]:
    """Wraps one whole report run. Always a new trace, whatever span happens to be active."""
    trace_id = None
    try:
        with _tracer.start_as_current_span(
            "report", context=trace.set_span_in_context(trace.INVALID_SPAN),
            attributes={"finsight.orchestrator": orchestrator},
        ) as span:
            trace_id = span.get_span_context().trace_id
            handle = ReportTrace(span)
            yield handle
    finally:
        summary = _writer.take_summary(trace_id)  # also on failure, or summaries of failed runs pile up
    handle.summary = summary


def step(name: str):
    """Wraps one agent step. An exception marks the step failed and still propagates."""
    return _tracer.start_as_current_span(name)


class LLMCall:

    def __init__(self, span, model: str, base_url: Optional[str]):
        self._span, self._model, self._base_url = span, model, base_url

    def record_usage(self, usage: Optional[dict]) -> None:
        if not usage:
            return
        try:
            self._span.set_attribute("gen_ai.usage.input_tokens", int(usage.get("prompt_tokens") or 0))
            self._span.set_attribute("gen_ai.usage.output_tokens", int(usage.get("completion_tokens") or 0))
            cost = cost_usd(usage, self._model, self._base_url)
            if cost is not None:
                self._span.set_attribute("finsight.cost_usd", cost)
        except Exception as e:
            logger.warning(f"[tracing] could not record usage (non-fatal): {e}")

    def record_attempt(self, attempt: int) -> None:
        self._span.set_attribute("finsight.llm.attempts", attempt)


@contextmanager
def llm_call(model: str, base_url: Optional[str] = None) -> Iterator[LLMCall]:
    """Wraps one generate() call, retries included. base_url=None means the model runs on this machine."""
    with _tracer.start_as_current_span("llm.generate", attributes={"gen_ai.request.model": model}) as span:
        yield LLMCall(span, model, base_url)
