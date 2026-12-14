# Interview prep: 30 likely questions

**Architecture and LangGraph**
1. *Why a StateGraph rather than a ReAct agent?* The flow has fixed stages, two explicit decisions and hard bounds; a graph makes routing inspectable, testable and bounded. A free-roaming agent would be harder to bound and to evaluate.
2. *Explain every state field.* See README "State fields". Group them: clarification, retrieval, analysis, diagnostics/output.
3. *Why dicts in state, not Pydantic objects?* Checkpointer-safe serialisation; Pydantic is applied at node boundaries (`Model(**state[..])`) for validation.
4. *What are reducers and where do you use them?* `operator.add` on `batch_results`, `warnings`, `errors`, `assumptions` so parallel `Send` branches append instead of overwrite.
5. *How does `Send` work here?* `route_after_evidence` returns one `Send("analyze_batch", payload)` per batch; they run in the same superstep; `aggregate_results` runs after all finish.
6. *How are loops bounded?* Clarify ≤ 2 rounds (+ vague exit); broaden `retry_count` < 2; `recursion_limit=60`; fetch calls per round ≤ 6; pages ≤ 4.
7. *Why does `evidence_check` exist as its own node?* So the exhausted-retries warning and `evidence_sufficient` flag are state, and the router stays a pure function.
8. *Why split intake and assess_clarity?* Extraction and judgement are different prompts/failure modes; separate nodes keep each output schema small and testable.

**Human-in-the-loop**
9. *How does `interrupt()` work?* It raises a special exception, the checkpointer persists state, the run returns an interrupt payload. On `Command(resume=x)` the node restarts from its top and `interrupt()` returns `x`.
10. *Consequence of node re-execution?* Nothing with side effects (LLM calls, API calls, writes) before `interrupt()`; in `clarify` it is the first statement.
11. *Why a checkpointer and a unique thread_id?* Without it there is nothing to resume; unique ids isolate concurrent users (tested).
12. *Vague answers?* `is_vague` on all answers → `force_proceed` → assess_clarity proceeds with default assumptions that are stored and printed in the brief; partial vagueness gets one more round max.
13. *Is the UI faking the pause?* No: UI only reads `get_state().tasks[].interrupts` and sends `Command(resume=...)`; tests drive the same path without a UI.
14. *What if the server restarts?* `InMemorySaver` is lost; swap for SQLite/Postgres saver.

**Tool calling and data**
15. *How does the model "decide" to use the tool?* `llm.bind_tools([tool])` receives the plan; it chooses per-call args (title, pages, date window). I validate/clamp args and fall back to plan-derived calls if the model produces none (logged as a warning).
16. *Why doesn't the tool result go back into the LLM?* Raw postings are untrusted and large; they go to state, not context. The LLM sees only compact, tagged text in later steps.
17. *Rate limits and failures?* Bounded retries (3) with exponential backoff, `Retry-After` honoured, auth errors not retried and routed to a degraded brief, partial pagination failure keeps earlier pages.
18. *Dedup strategy?* Stable id first, then normalised (title, company, location); salary is merged from the duplicate if the first lacks it. Known gap: same job reposted by different agencies with different company names.
19. *How do you broaden without drifting?* Requirements are immutable during broadening; only date window, radius and *synonym* titles change; relevance always uses the original role.

**Analysis and statistics**
20. *Why deterministic stats?* Reproducibility, auditability; the assessment says every number must trace to postings.
21. *Percentile method?* Linear interpolation (numpy default); tested by hand-computed values. Needs ≥ 3 postings.
22. *Hourly vs annual?* Values under a per-currency threshold are treated as hourly ×2080 and flagged; plausibility bounds catch the rest. It's a heuristic and I say so.
23. *Currencies?* One per report; others excluded, never converted.
24. *Salary data?* Himalayas structured pay is normalized when currency and pay period are supported. Remotive exposes
    salary as free text, which the app intentionally excludes from salary statistics.
25. *How do you avoid double-counting across batches?* Posting ids are unique after dedup and aggregation is keyed by id; tested with >200 postings.
26. *Skill normalisation?* Alias table → canonical names; a skill must literally appear in the posting (word-boundary regex) or it is dropped.

**Output quality and safety**
27. *Justify confidence thresholds.* 30 / 10 by sample-size reasoning, plus downgrades for wide spread or failed batches. Judgement calls, documented.
28. *What stops the LLM inventing numbers?* The narrative only sees FACTS; `numbers_grounded` rejects text with any unseen number (except 1-3) and falls back to templates.
29. *Prompt injection?* Strip/truncate, tag as untrusted, detect phrases, schema-constrained outputs, no tool access in the analysis steps; an injected posting is tested.
30. *What would you do differently / honest weaknesses?* Title-only relevance, truncated descriptions, uncalibrated outlook thresholds, mocked-only test evidence for live APIs. Next: eval set with labelled relevance, persistent checkpointer, Store for preferences.
