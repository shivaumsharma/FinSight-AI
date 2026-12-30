"""
jobs.py

Runs research jobs in a background worker and writes their outcome to
SQLite (app/api/db.py).

Concurrency: max_workers is resolved dynamically (see
_resolve_max_workers), not a fixed 1. In local mode it's hard-pinned to
1 in code regardless of any env var -- `llama-cpp-python`'s `Llama`
context (app/rag/report_generator.py) is shared as a process-wide
singleton and not documented as safe for concurrent generate() calls
from multiple threads; a bigger pool there wouldn't add real
concurrency, it would add a real risk of corrupting/crashing concurrent
local-model calls. In hosted mode the LLM itself is no longer the
blocker, but MAX_CONCURRENT_JOBS still *defaults* to 1 -- raising it is
a deliberate, separate step that requires auditing the rest of the
pipeline for concurrent-access safety first (SEC EDGAR's hard rate
limit, Finnhub/News free-tier caps, the shared FinBERT model, the
shared ChromaDB client, the narrative Redis cache's check-then-set
path -- none of that is audited by this change). See
_resolve_max_workers()'s own docstring.

Writes the PDF to reports/{job_id}.pdf on completion and stores the
*path*, not the bytes, in SQLite -- see db.py's module docstring for
why persistence exists at all (surviving a restart), which a
still-in-memory PDF blob would have quietly defeated.
"""

import inspect
import logging
import os
from typing import Any, Callable, Dict, Optional

from app.api import auth, db
from app.api.serialization import context_to_api_dict
from app.core.llm_provider import LLMProviderError, get_llm_provider, is_local_provider
from app.core.logger import ResearchLogger
from app.core.paths import REPORTS_DIR, RESEARCH_LOG_DIR  # noqa: F401 -- re-exported; see app/core/paths.py
from app.reasoning.call_tracker import log_tracked_call
from concurrent.futures import ThreadPoolExecutor

# Uses the root logger's handler/level/format configured once by
# main.py's logging.basicConfig() call at import time -- see there.
logger = logging.getLogger(__name__)

# In-memory, per-job real-progress signal for the hand_rolled
# orchestrator only (see ResearchAgent.run()'s on_step callback) --
# {"plan": [tool_name, ...], "completed": [tool_name, ...], "current":
# tool_name or None}. Deliberately NOT persisted to SQLite: this is
# ephemeral, high-frequency, non-critical data (a lost in-flight
# progress signal across a restart just means the frontend falls back
# to its simulated-timer estimate, same as it always has) -- the same
# "no new table for something this disposable" reasoning db.py's own
# module comments use elsewhere (e.g. model-compare not being
# persisted). Populated by _on_step inside _run_job, read via
# get_job_progress by main.py's GET /v1/research/{job_id}, and cleaned
# up in _run_job's own finally block so it never leaks across jobs.
_job_progress: Dict[str, Dict[str, Any]] = {}


def _resolve_max_workers() -> int:
    """
    Local mode: hard-pinned to 1, ignoring MAX_CONCURRENT_JOBS entirely
    -- "enforced in code, not left to config" means a misconfigured env
    var (MAX_CONCURRENT_JOBS=99 with LLM_PROVIDER=local) must not be
    able to raise this, not just that the default is safe.

    Hosted mode: MAX_CONCURRENT_JOBS env var, defaulting to 1 -- see
    this module's docstring for why the default doesn't jump to a
    bigger number just because the LLM stopped being the blocker.
    Explicit opt-in (setting the env var) still works once the rest of
    the pipeline has actually been audited for concurrent access.
    """
    if is_local_provider():
        return 1
    return int(os.environ.get("MAX_CONCURRENT_JOBS", "1"))


_executor = ThreadPoolExecutor(max_workers=_resolve_max_workers())


def _hand_rolled_factory():
    from app.agents.research_agent import ResearchAgent
    return ResearchAgent()


def _langgraph_factory():
    from app.agents.langgraph_agent import LangGraphResearchAgent
    return LangGraphResearchAgent()


# Factory functions, not the classes directly -- ResearchAgent's own
# import chain pulls in ToolRegistry's full model/network stack (torch,
# transformers, chromadb, llama-cpp-python) via all 9 tool classes at
# import time. Deferring the import into these factories means
# `import app.api.jobs` (and anything that imports it, like
# app.api.main) stays free of that stack until a job actually runs and
# a real orchestrator is genuinely needed -- app/tests/test_api.py
# overrides these entries with lightweight stub agents and never
# triggers the real imports at all, matching the same "defer the
# expensive import" pattern already used in langgraph_agent.py.
ORCHESTRATORS = {
    "hand_rolled": _hand_rolled_factory,
    "langgraph": _langgraph_factory,
}


def _notify_job_complete(job_id: str) -> None:
    """
    Best-effort Web Push notification for one terminal job -- called
    from _run_job's outermost finally block (see there) so it fires
    exactly once regardless of which completion path was taken, never
    from any of the individual mark_done/mark_error call sites
    directly (four call sites that could each independently forget to
    notify, or notify twice, is worse than one that can't).

    Re-reads the job's own row from SQLite rather than being passed
    the result/error in-memory -- this runs after every branch above
    has already committed its outcome to the database, so the DB row
    is the one source of truth regardless of which branch ran.

    A failure ANYWHERE in this function (a subscription's push service
    unreachable, a malformed row, pywebpush itself raising) must never
    propagate -- same "non-fatal" principle already applied to
    ResearchLogger.save() a few lines up in _run_job. Whether a user
    got notified is never why a research job's own recorded status
    changes.
    """
    try:
        from pywebpush import WebPushException

        job = db.get_job(job_id)
        if job is None or job["user_id"] == "anonymous":
            return

        subscriptions = db.get_push_subscriptions(job["user_id"])
        if not subscriptions:
            return

        if job["status"] == db.STATUS_DONE:
            result = job["result"] or {}
            ticker = result.get("ticker", "your report")
            rating = (
                result.get("report_data", {}).get("recommendation", {}).get("rating")
            )
            title = f"{ticker} report ready"
            body = f"Rating: {rating}" if rating else "Your research report is ready."
        else:
            title = "Research job failed"
            body = job.get("error_message") or "Something went wrong while researching this."

        for sub in subscriptions:
            try:
                auth.send_push_notification(sub, title, body, job["status"])
            except WebPushException as e:
                status_code = getattr(e.response, "status_code", None)
                if status_code in (404, 410):
                    # The push service itself says this subscription is
                    # permanently dead (browser unsubscribed, or the
                    # subscription simply expired on its end) -- not a
                    # transient failure worth ever retrying.
                    db.remove_push_subscription(sub["endpoint"])
                else:
                    logger.warning(f"[job {job_id}] push notification failed for one subscription (non-fatal): {e}")
            except Exception as e:
                logger.warning(f"[job {job_id}] push notification failed for one subscription (non-fatal): {e}")

    except Exception as e:
        logger.warning(f"[job {job_id}] _notify_job_complete failed entirely (non-fatal): {e}")


def _run_job(job_id: str, question: str, orchestrator_name: str,
             agent_factory: Optional[Callable] = None) -> None:
    """
    Runs entirely inside a ThreadPoolExecutor worker thread with no
    caller ever calling .result() on the submitted Future -- so ANY
    exception that escapes this function, including a bug in this
    function's OWN error-handling code, is silently discarded by
    concurrent.futures with no log, no trace, nothing. The job's row
    would then sit at RUNNING until the timeout sweep in db.py catches
    it minutes later. The outer try/except below exists specifically
    as a last-resort safety net against that -- it wraps the more
    specific handling, not the other way around, so a bug in the
    specific handlers still gets caught and reported instead of
    propagating past this function silently. (Found the hard way: an
    earlier version of this function had exactly this bug -- a typo'd
    reference inside the `except TickerNotFoundError` clause raised its
    own NameError while handling the original exception, and every job
    in the test suite hung at RUNNING forever until that was traced
    down to a missing import.)
    """
    db.mark_running(job_id)

    try:
        try:
            # Imported first, before anything below that can raise --
            # `except TickerNotFoundError` further down references this
            # name, and Python resolves that reference by checking every
            # except clause in order against the raised exception, which
            # means it evaluates the *name* TickerNotFoundError even when
            # a completely different exception (e.g. LLMProviderError from
            # get_llm_provider() below) is what's actually propagating.
            # Because this import is inside the function, Python treats
            # TickerNotFoundError as a local variable for the function's
            # entire scope -- if nothing has bound it yet when an
            # exception fires, that lookup itself raises UnboundLocalError,
            # masking the real exception and falling through to the
            # outer safety net as an opaque INTERNAL_ERROR instead of the
            # real error code. (Exactly the class of bug this function's
            # own docstring already warns about from a past incident --
            # re-caused here by originally placing get_llm_provider()
            # before this import instead of after it.)
            from app.data.market_data import TickerNotFoundError

            # Reset before the run, read after -- safe as a shared-singleton
            # reset specifically BECAUSE _resolve_max_workers() defaults to a
            # single worker even in hosted mode (see this module's docstring).
            # Concurrent jobs would need per-job usage tracking, which this
            # does not attempt -- a documented limitation of today's default,
            # not an oversight; raising MAX_CONCURRENT_JOBS without also fixing
            # this would make usage numbers meaningless across overlapping jobs.
            #
            # Inside this try (not above it, where it lived before) --
            # get_llm_provider() raises LLMProviderError when hosted config
            # is missing/bad, and that used to happen before any exception
            # handling was in scope at all, so it escaped _run_job entirely
            # uncaught -- silently dropped by concurrent.futures, leaving the
            # job stuck at RUNNING until the timeout sweep catches it minutes
            # later. Caught in CI (no real hosted credentials configured)
            # via test_run_job_maps_llm_provider_error_to_structured_code --
            # passed locally only because a real .env with working
            # LLM_BASE_URL/LLM_API_KEY/LLM_MODEL masked it.
            provider = get_llm_provider()
            provider.reset_usage()

            # Same "NULL/unset defaults to Moderate at read time" convention
            # main.py's GET /v1/auth/me already uses for this exact column
            # (see that endpoint's own comment) -- reused here rather than
            # invented fresh, so a fresh signup or a pre-migration row
            # behaves identically whether it's read from the profile
            # endpoint or (as here) from inside the pipeline itself.
            job_row = db.get_job(job_id)
            risk_tolerance = "Moderate"
            if job_row is not None:
                owner = db.get_user_by_id(job_row["user_id"])
                if owner and owner.get("risk_tolerance"):
                    risk_tolerance = owner["risk_tolerance"]

            agent = (agent_factory or ORCHESTRATORS[orchestrator_name])()

            def _on_step(step: str) -> None:
                progress = _job_progress.setdefault(job_id, {"plan": [], "completed": [], "current": None})
                if step.startswith("__plan__:"):
                    plan_str = step[len("__plan__:"):]
                    progress["plan"] = plan_str.split(",") if plan_str else []
                    progress["completed"] = []
                    progress["current"] = None
                    return
                if progress["current"] is not None:
                    progress["completed"].append(progress["current"])
                progress["current"] = step

            # Only pass kwargs the agent's own run() actually declares --
            # ResearchAgent/LangGraphResearchAgent both accept
            # risk_tolerance now, but a handful of lightweight test-double
            # agents (app/tests/test_api.py, test_llm_provider.py,
            # test_portfolio.py, test_push_notifications.py,
            # test_watchlist.py -- swapped in via ORCHESTRATORS monkeypatch
            # or the agent_factory param) still only implement
            # `run(self, question)`, the narrower pre-this-feature
            # contract. Introspecting the real bound method here (rather
            # than branching on orchestrator_name/agent_factory, which
            # can't tell a real agent from a stub registered the same way)
            # keeps every existing stub working unchanged while the real
            # orchestrators get both kwargs. Real per-step progress
            # (on_step) is further restricted to the hand_rolled
            # orchestrator only, by design -- see this module's own
            # docstring on the LangGraph path keeping the frontend's
            # simulated timer instead.
            run_params = inspect.signature(agent.run).parameters
            run_kwargs: Dict[str, Any] = {}
            if "risk_tolerance" in run_params:
                run_kwargs["risk_tolerance"] = risk_tolerance
            if orchestrator_name == "hand_rolled" and "on_step" in run_params:
                run_kwargs["on_step"] = _on_step

            context = agent.run(question, **run_kwargs)

            # Logged server-side so every job is recorded whichever client
            # submitted it (web, curl, ...): only the server has the raw
            # ResearchContext. See app/core/logger.py for why this exists.
            try:
                ResearchLogger(log_directory=str(RESEARCH_LOG_DIR)).save(context)
            except Exception as e:
                logger.warning(f"[job {job_id}] ResearchLogger.save failed (non-fatal): {e}")

            pdf_path = None
            if context.pdf_bytes:
                REPORTS_DIR.mkdir(exist_ok=True)
                pdf_path = str(REPORTS_DIR / f"{job_id}.pdf")
                with open(pdf_path, "wb") as f:
                    f.write(context.pdf_bytes)

            result = context_to_api_dict(context)
            usage = provider.get_last_usage()
            result["llm_usage"] = usage
            # Latency, tokens and cost for this run and each of its steps (app/core/tracing.py).
            result["run_stats"] = context.metadata.get("run_stats")
            if usage:
                logger.info(f"[job {job_id}] {context.ticker}: llm_usage={usage}")
            db.mark_done(job_id, result, pdf_path)

            try:
                log_tracked_call(job_id, result)
            except Exception as e:
                # Same non-fatal convention as ResearchLogger.save above
                # -- the scoreboard is a secondary feature; it must
                # never be able to take down report completion.
                logger.warning(f"[job {job_id}] log_tracked_call failed (non-fatal): {e}")

        except TickerNotFoundError as e:
            db.mark_error(job_id, "TICKER_NOT_FOUND", str(e))
        except LLMProviderError as e:
            # The structured error the task asks for -- without this,
            # a hosted-provider outage falls into the generic
            # PIPELINE_ERROR catch-all below, losing the distinction
            # between "the pipeline has a bug" and "the LLM backend is
            # down," which a real client needs to tell apart (retry
            # later vs. report a bug).
            db.mark_error(job_id, "LLM_PROVIDER_ERROR", str(e))
        except Exception as e:
            db.mark_error(job_id, "PIPELINE_ERROR", str(e))

    except Exception as e:
        # The last-resort net described above -- a failure in the
        # handling above itself. Best-effort: db.mark_error could
        # theoretically fail too (e.g. disk full), in which case there
        # is genuinely nothing left to do but let the timeout sweep
        # catch it eventually. Logged at error level either way -- this
        # branch means a bug in this function's OWN error handling, not
        # just an ordinary pipeline failure, and was previously silent.
        logger.error(f"[job {job_id}] unhandled error in job runner: {e}")
        try:
            db.mark_error(job_id, "INTERNAL_ERROR", f"Unhandled error in job runner: {e}")
        except Exception:
            pass

    finally:
        # Runs after every branch above, success or any of the error
        # paths -- see _notify_job_complete's own docstring for why
        # this is the one place it's called from, not each mark_done/
        # mark_error site individually.
        _notify_job_complete(job_id)

        # Same reasoning: this job's row in the in-memory progress store
        # (see _job_progress's own module-level comment) is only ever
        # meaningful while the job is actually running -- once it's
        # terminal (done/error, whichever branch above ran, or even the
        # outer safety net), there is no more progress to report and
        # leaving the entry behind would just leak memory across the
        # process's lifetime. pop(..., None) rather than del: a job that
        # never reached ResearchAgent.run() at all (e.g. get_llm_provider()
        # raised first) never had an entry to begin with.
        _job_progress.pop(job_id, None)

        # No row means the account was deleted while this report was running, so its PDF must go too.
        try:
            if db.get_job(job_id) is None:
                (REPORTS_DIR / f"{job_id}.pdf").unlink(missing_ok=True)
        except Exception as e:
            logger.error(f"[job {job_id}] could not check for a deleted account's PDF: {e}")


def get_job_progress(job_id: str) -> Optional[Dict[str, Any]]:
    """Real per-step progress for a hand_rolled-orchestrator job still in
    flight -- see _job_progress's own module-level comment. None for a
    job that hasn't reached ResearchAgent.run()'s planning stage yet, is
    running under langgraph (on_step is never wired up for that path,
    see _run_job), or has already finished (this module's own finally
    block above pops the entry) -- GET /v1/research/{job_id} in main.py
    must treat None as "no real signal yet," not an error."""
    return _job_progress.get(job_id)


def enqueue_job(
    job_id: str, question: str, orchestrator: str = "hand_rolled",
    agent_factory: Optional[Callable] = None,
) -> None:
    """
    Hands an already-created job row off to the worker pool -- row
    creation itself now happens in main.py via db.create_job_if_under_limit
    (the atomic count-and-insert that closes the quota race; see its own
    docstring), not here, so this is just the executor.submit() half of
    what used to be a single submit_job() that also created the row.
    Company-name validation (resolve_companies/NoCompanyDetectedError)
    happens in main.py's endpoint handler before either step, not here --
    a request that fails that check should never create a row or occupy
    the single worker slot at all.
    """
    _executor.submit(_run_job, job_id, question, orchestrator, agent_factory)
