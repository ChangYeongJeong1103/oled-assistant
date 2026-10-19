"""LangSmith hooks stay inert when tracing is off and never reach fake clients."""
import observability
from agent_graph import GraphAgentAssistant
from agent_runtime import AgentAssistant
from agent_tools import EvidenceLedger, SearchTool, _search_span_outputs
from test_graph import CID, DOC, Client, Retriever, answer, defaults, plan, review, tool  # noqa: F401 - autouse config fixture


def test_tracing_needs_flag_and_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    client = object()
    assert observability.wrap_openai_client(client) == (client, False)


def test_run_data_is_hidden_at_any_depth():
    payload = {"question": "q", "run_data": {"ledger": ["chunk"]}, "output": {"run_data": {}, "answer": "a"}}
    assert observability._hide_run_data(payload) == {"question": "q", "output": {"answer": "a"}}


def test_trace_run_id_matches_root_run_only_when_enabled(monkeypatch):
    replies = [plan(), tool("search_documents", query="FIrpic"), answer(), review()]
    assert "trace_run_id" not in GraphAgentAssistant(Retriever(), Client(replies)).query("What is FIrpic?")["agent"]

    run_ids = []
    original = observability.run_config
    def recording_config(*args, **kwargs):
        cfg = original(*args, **kwargs)
        run_ids.append(str(cfg["run_id"]))
        return cfg
    outcomes = []
    monkeypatch.setattr(observability, "run_config", recording_config)
    monkeypatch.setattr(observability, "enabled", lambda: True)
    # Record instead of uploading; the test must never reach the LangSmith API.
    monkeypatch.setattr(observability, "record_outcome", lambda run_id, result: outcomes.append(str(run_id)))
    result = GraphAgentAssistant(Retriever(), Client(replies)).query("What is FIrpic?")
    assert result["agent"]["trace_run_id"] == run_ids[0] == outcomes[0]


def test_search_span_keeps_scores_but_not_chunk_text():
    response = SearchTool(Retriever()).search("FIrpic", EvidenceLedger())
    span = _search_span_outputs(response)
    assert span["results"][0]["chunk_id"] == CID and "lock_wait_s" in span
    assert DOC.page_content not in str(span)


def test_outcome_feedback_values(monkeypatch):
    sent = {}
    monkeypatch.setattr(observability, "send_feedback", lambda run_id, scores, comment=None: sent.update(scores))
    result = {"mode": "NO_ANSWER_IN_DOCS", "relevance_score": .82,
              "agent": {"stop_reason": "insufficient_evidence", "route": "light", "escalated": True}}
    observability.record_outcome("run", result)
    assert sent["outcome.mode"] == "NO_ANSWER_IN_DOCS" and sent["outcome.no_answer"] is True
    assert sent["outcome.max_relevance"] == .82 and sent["outcome.error"] is False


def test_feedback_is_sent_in_background_without_extending_retention(monkeypatch):
    calls = []
    class FeedbackClient:
        def create_feedback(self, run_id, **kwargs):
            calls.append(kwargs)
    monkeypatch.setattr(observability, "setup", lambda project=None: True)
    monkeypatch.setattr(observability, "_shared_client", lambda: FeedbackClient())
    observability.send_feedback("run", {"human.thumbs": 1, "outcome.mode": "RAG", "skipped": None})
    observability.wait(observability._pending_feedback, timeout=5)
    assert [call["key"] for call in calls] == ["human.thumbs", "outcome.mode"]
    assert all(call["extend_trace_retention"] is False for call in calls)
    assert calls[0]["score"] == 1.0 and calls[1]["value"] == "RAG"


def test_invalid_grounding_sends_no_claim_rate():
    from evaluate_agent import feedback_scores

    record = {"expected_mode": "RAG", "mode": "RAG", "mode_correct": True, "false_rejection": False,
              "false_acceptance": False, "claim_count": 2, "unsupported_claims": 0,
              "key_points_covered": 1.0, "source_hit": True}
    assert feedback_scores({**record, "grounding_valid": True})["eval.unsupported_claim_rate"] == 0.0
    assert feedback_scores({**record, "grounding_valid": False})["eval.unsupported_claim_rate"] is None


def test_langsmith_extra_only_sent_to_wrapped_client():
    replies = [plan(domain="out_of_domain")]
    plain, wrapped = Client(replies), Client(replies)
    AgentAssistant(Retriever(), plain).query("Cake?")
    agent = AgentAssistant(Retriever(), wrapped)
    agent.traced = True
    agent.query("Cake?")
    assert "langsmith_extra" not in plain.requests[0]
    assert wrapped.requests[0]["langsmith_extra"]["name"] == "openai.planner"
