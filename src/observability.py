"""LangSmith tracing that mirrors the local agent trace and evaluation scores.

Tracing is on only when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are both set.
Every function here fails open: a LangSmith problem logs a warning and never changes an answer.
The local JSONL trace and evaluation JSON remain the source of truth while both are compared.
"""
import functools
import os
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor, wait

from utils import logger

ROOT_RUN_NAME = "oled-assistant.turn"

# One background thread sends feedback, so a slow upload never delays an answer.
_feedback_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="langsmith-feedback")
_pending_feedback = []


def enabled():
    """Return True when LangSmith tracing is switched on and has an API key."""
    flag = os.getenv("LANGSMITH_TRACING", "").strip().lower() in ("1", "true", "yes", "on")
    return flag and bool(os.getenv("LANGSMITH_API_KEY"))


def _hide_run_data(payload):
    """Drop the `run_data` snapshot from traced inputs and outputs.

    Every graph node carries the full request snapshot, including retrieved chunks.
    Uploading it would repeat the same data in every node, while the trace stays readable without it.
    """
    if not isinstance(payload, dict):
        return payload
    return {key: _hide_run_data(value) for key, value in payload.items() if key != "run_data"}


@functools.lru_cache(maxsize=1)
def _shared_client():
    """Create one LangSmith client for LangGraph, the OpenAI wrapper and feedback.

    `configure` makes the LangGraph tracer and the OpenAI wrapper use this client, so `_hide_run_data` applies to both.
    Returns None when the client cannot be created.
    """
    try:
        from langsmith import Client, configure

        client = Client(hide_inputs=_hide_run_data, hide_outputs=_hide_run_data)
        configure(client=client)
        return client
    except Exception as exc:  # noqa: BLE001 - tracing must never stop the app
        logger.warning("LangSmith disabled: %s", exc)
        return None


def setup(project=None):
    """Prepare the shared client and return True when tracing is active.

    `project` overrides `LANGSMITH_PROJECT` for this process.
    LangSmith caches the project name on first use, so call this before the first traced request.
    """
    if project:
        os.environ["LANGSMITH_PROJECT"] = project
    return enabled() and _shared_client() is not None


def wrap_openai_client(client):
    """Return `(client, traced)`, where `traced` says whether LLM calls are recorded.

    The wrapper only records calls.
    Retries, timeouts and `store=False` are still controlled by `AgentAssistant.respond()`.
    """
    if not setup():
        return client, False
    try:
        from langsmith.wrappers import wrap_openai

        return wrap_openai(client), True
    except Exception as exc:  # noqa: BLE001
        logger.warning("LangSmith OpenAI wrapper unavailable: %s", exc)
        return client, False


@functools.lru_cache(maxsize=1)
def app_version():
    """Return the Cloud Run revision in production or the git commit locally."""
    revision = os.getenv("K_REVISION")
    if revision:
        return revision
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_config(features, thread_id=None):
    """Return the LangGraph config keys that name and label one traced request.

    LangGraph uses these keys only for tracing callbacks, so they do not change graph behavior.
    `thread_id` groups a conversation in the LangSmith Threads view.
    """
    metadata = {**features, "app_version": app_version()}
    if thread_id:
        metadata["thread_id"] = thread_id
    return {
        "run_name": ROOT_RUN_NAME,
        "run_id": uuid.uuid4(),
        "tags": ["oled-assistant"],
        "metadata": metadata,
    }


def _post_feedback(run_id, scores, comment):
    """Upload each score as one feedback entry without extending the trace's retention."""
    client = _shared_client()
    for key, score in scores.items():
        if score is None:
            continue
        payload = {"value": score} if isinstance(score, str) else {"score": float(score)}
        try:
            # The root run is its own trace, so `trace_id` equals `run_id`.
            # The SDK default would also extend the trace's retention.
            client.create_feedback(run_id, key=key, trace_id=run_id, comment=comment,
                                   extend_trace_retention=False, **payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LangSmith feedback %s failed for %s: %s", key, run_id, exc)


def send_feedback(run_id, scores, comment=None):
    """Queue scores for a traced request and skip scores that are None.

    Numbers and booleans become a score, which LangSmith can average and chart.
    Strings become a categorical value, such as an answer mode.
    """
    if not run_id or not setup():
        return
    _pending_feedback[:] = [future for future in _pending_feedback if not future.done()]
    _pending_feedback.append(_feedback_pool.submit(_post_feedback, run_id, dict(scores), comment))


def record_outcome(run_id, result):
    """Attach the request outcome as `outcome.*` feedback for filtering, charts and automation rules.

    The outcome is known only after the graph finishes, when the root run's metadata is already fixed.
    For example, `outcome.no_answer = 1` with a high `outcome.max_relevance` finds refusals worth reviewing.
    """
    agent = result.get("agent", {})
    mode = result.get("mode")
    send_feedback(run_id, {
        "outcome.mode": mode,
        "outcome.stop_reason": agent.get("stop_reason"),
        "outcome.route": agent.get("route"),
        "outcome.no_answer": mode == "NO_ANSWER_IN_DOCS",
        "outcome.error": mode == "ERROR",
        "outcome.escalated": agent.get("escalated"),
        "outcome.max_relevance": result.get("relevance_score"),
    })


def flush(timeout=10):
    """Wait up to `timeout` seconds for queued traces and feedback to upload."""
    if not setup():
        return
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        # LangGraph hands runs to the client from its own thread pool, so wait for that first.
        wait_for_all_tracers()
        _shared_client().flush(timeout=timeout)
        wait(list(_pending_feedback), timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LangSmith flush failed: %s", exc)
