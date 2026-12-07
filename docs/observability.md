# Observability (LangSmith)

LangSmith tracing runs in the deployed app, local runs and the evaluation scripts. It records what the local system already records, in a form that is easier to search and compare: one trace per question instead of one line in `logs/agent_traces.jsonl`, and evaluation scores as feedback on each trace instead of only in result JSON. The local trace, the evaluation JSON and the cost calculation remain the source of truth. All LangSmith code is in `src/observability.py`.

## Configuration

The Cloud Run service and the local `.env` set the first three variables.

| Variable | Purpose |
|---|---|
| `LANGSMITH_TRACING=true` | Turns tracing on; both this and the key are required |
| `LANGSMITH_API_KEY` | LangSmith API key |
| `LANGSMITH_PROJECT` | Project for app traces, e.g. `oled-assistant` |
| `LANGSMITH_EVAL_PROJECT` | Project for evaluation traces; default `oled-assistant-eval` |
| `LANGSMITH_TRACING_SAMPLING_RATE` | Optional; traces only a share of requests when traffic grows |

Every LangSmith call fails open: an upload or client error logs a warning and never changes an answer. The offline tests force tracing off, so in tests nothing is wrapped, nothing is uploaded and the rating widget is hidden.

## What one trace contains

```text
oled-assistant.turn                     root: one user question
  plan → openai.planner
  route
  team                                  or research / escalate
    worker {1, sub-questions}
      openai.worker1, search_documents, openai.worker1
    worker {2, sub-questions}
      openai.worker2, search_documents, openai.worker2
    openai.orchestrator
    openai.reviewer
  finish
```

- **Graph nodes**: recorded by LangGraph from the run config set in `GraphAgentAssistant.stream()`.
- **LLM calls**: the OpenAI client is wrapped once, and each call is named by its role with the retry attempt in metadata. Retries, timeouts and `store=False` are still controlled by `respond()`.
- **Searches**: `search_documents` records the query, candidate and survivor counts, maximum relevance, chunk IDs, relevance, reranker scores and the time spent waiting for the shared CPU lock.
- **Workers**: parallel workers run in a context-copying thread pool, so their calls stay inside the request's trace.
- **Root metadata**: active features and models, `app_version` (the Cloud Run revision, or the git commit locally) and `thread_id`. The Threads view groups a conversation by `thread_id`.

The root run ID is returned as `agent.trace_run_id`. It is written to `logs/agent_traces.jsonl` and to evaluation records, so a local record and its LangSmith trace can be matched.

## Feedback keys

| Key | Type | Source |
|---|---|---|
| `outcome.mode`, `outcome.stop_reason`, `outcome.route` | Category | Every traced request |
| `outcome.no_answer`, `outcome.error`, `outcome.escalated` | 0 / 1 | Every traced request |
| `outcome.max_relevance` | Score | Every traced request |
| `eval.mode_correct`, `eval.false_rejection`, `eval.false_acceptance` | 0 / 1 | `evaluate_agent.py`, `evaluate_multiturn.py` |
| `eval.unsupported_claim_rate`, `eval.key_point_coverage`, `eval.source_hit` | Score | Same |
| `eval.interpretation_correct` | 0 / 1 | `evaluate_multiturn.py` |
| `human.thumbs` | 0 / 1 | The rating widget under each answer |

The outcome is known only after the graph finishes, so it is sent as feedback instead of root metadata. Feedback can be filtered, charted and used in LangSmith automation rules without extra code. For example, `outcome.no_answer = 1` with `outcome.max_relevance > 0.7` finds refusals worth reviewing, and `human.thumbs = 0` lists disliked answers.

Each eval score uses the same population as the summary: false rejection only for answerable questions, false acceptance only for questions that should be refused, and claim metrics only for `RAG` answers. An answer with invalid grounding (`grounding_valid=false`) sends no claim rate, because its partial extraction would look like 0% unsupported. A rating is accepted once per answer; the widget locks after the first choice so a change cannot create a second entry.

## Data in traces

- The per-node `run_data` snapshot is dropped before upload, so the evidence ledger is not repeated in every node.
- The search span keeps chunk IDs and scores but not chunk text.
- LLM spans contain the prompts the model received. These include questions, conversation history and the text of retrieved chunks. Keep the LangSmith workspace private and do not publish trace links.

## Evaluation

The evaluation scripts send their traces to `LANGSMITH_EVAL_PROJECT`, so app traffic and evaluation runs stay separate. Feedback is sent after the result JSON is saved, and uploads are flushed before the script exits. The judge's own calls are not traced. `--rejudge` does not upload feedback yet.

## Cloud Run

The deployed service reads the key from the Secret Manager secret `langsmith-api-key`, and its runtime service account `oled-assistant-sa` has access to it. OpenAI itself needs no secret, because the service authenticates with workload identity federation. `LANGSMITH_TRACING=true` and `LANGSMITH_PROJECT=oled-assistant` are set as environment variables. The setup was:

```bash
printf '%s' "lsv2_..." | gcloud secrets create langsmith-api-key --data-file=-
gcloud secrets add-iam-policy-binding langsmith-api-key \
  --member="serviceAccount:RUNTIME_SERVICE_ACCOUNT" --role="roles/secretmanager.secretAccessor"
gcloud run services update oled-assistant --region=us-west2 \
  --update-secrets=LANGSMITH_API_KEY=langsmith-api-key:latest \
  --update-env-vars=LANGSMITH_TRACING=true,LANGSMITH_PROJECT=oled-assistant
```

An expired key stops tracing without affecting answers. To rotate it, add a new version with `gcloud secrets versions add langsmith-api-key --data-file=-` and run the `services update` command again so new instances read it.

The service uses request-based CPU allocation. Streamlit keeps a WebSocket request open while a page is connected, so background uploads continue during a session.

## Feedback-driven updates

User feedback is collected, not applied automatically. Prompts, thresholds and routing rules are fixed settings shared by every request, so a change made for one disliked answer affects all later answers. Updates are therefore periodic:

1. **Collect**: every rating is stored as `human.thumbs` feedback, and filtering the `oled-assistant` project by `human.thumbs = 0` lists the disliked answers.
2. **Review in batches**: when enough feedback has accumulated, or before a planned upgrade, classify each case as a retrieval miss, a writing error, a reviewer miss or correct behavior. A correct refusal for content the corpus does not cover needs no change.
3. **Change only repeated causes**: a single case is recorded, not fixed.
4. **Add reviewed cases to a separate question file**: put them in `eval/questions_feedback.json` and run them with `evaluate_agent.py --questions`, so the frozen 50-question set stays comparable. The file is git-ignored because it holds real user questions; publish a case only after review.
5. **Gate and deploy**: keep a change only if the full evaluation improves, then compare traces before and after by `app_version`. A Cloud Run revision can be rolled back.

A thumbs-up is not ground truth. Users can prefer a fluent answer that is not grounded, so grounding stays judged by the evaluation pipeline and ratings only select cases to review. Reviewed ratings can later serve as preference data for fine-tuning.
