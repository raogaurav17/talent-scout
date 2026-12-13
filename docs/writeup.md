# Talent Market Scout: one-page write-up

**Architecture.** A LangGraph `StateGraph` with a typed `ScoutState` (TypedDict of JSON-friendly dicts). Twelve small nodes;
the two required decisions are conditional edges: *clear?* (`route_clarity`) and *enough postings?* (`route_after_evidence`,
which also fans out batches with `Send`). Loops are bounded twice: ≤ 2 clarification rounds, and `retry_count` < 2 for
broadening, plus a graph `recursion_limit`. Orchestration is separated from I/O (`adzuna.py`) and arithmetic (`analysis.py`,
`brief.py`); dependencies are injected via a `Deps` dataclass so the whole graph runs in tests with fakes. Key principle:
the LLM does language work (extract, judge relevance, phrase), code does every number. Narrative text that contains a
number absent from the computed facts is discarded; skills must literally appear in the posting.

**Human-in-the-loop.** `clarify` calls `interrupt()` with 1-3 questions; `InMemorySaver` + a per-run `thread_id` persist the
paused state; the UI/CLI resumes with `Command(resume=answers)` on the same thread. Vague answers ("idk") don't loop: the
graph proceeds with the model's default assumptions, which are written into the brief. An optional second interrupt lets
the user edit the search plan.

**Failure modes (honest).** (1) Relevance is judged mostly from titles, so look-alike titles slip through and good postings
with odd titles are dropped. (2) Adzuna snippets are truncated, so skills are under-counted and "most requested" is biased
toward what appears early in ads. (3) Salary is sparse and self-selected; hourly detection is a threshold heuristic and there
is no FX conversion. (4) The hiring outlook uses demand-only signals with hand-set thresholds; it is not validated against
time-to-hire and cannot see supply. (5) Sample size is capped by the target and by Adzuna paging, so volume ≠ market size.
(6) The LLM may still phrase insights awkwardly; the number guard catches invented figures but not wrong qualitative claims.
(7) In-memory checkpoints vanish on restart. (8) I could not exercise the live APIs in the build sandbox; tests are mocked
(real-API tests exist and skip without keys).

**What's next.** Persistent checkpointer + LangGraph Store for user preferences (currency); fetch full job pages where
terms allow; embeddings-assisted relevance with an eval set; calibrate outlook signals against labelled hiring outcomes;
trend over time; per-employer pay benchmarking; deployment with auth, rate-limit budgets and cost tracking.
