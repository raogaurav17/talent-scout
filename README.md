# Talent Market Scout

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed
talent-market brief built from real Adzuna job postings: demand, pay, skills, a hiring outlook, confidence tags and sources.

> **Honesty note.** Job postings are *observed employer demand*, not candidate supply. The hiring outlook is an
> evidence-limited heuristic and does **not** measure talent scarcity or time-to-hire. The posting sample is capped and is
> **not** the size of the market.

## Architecture

```mermaid
flowchart TD
    S([START]) --> I[intake<br/>LLM: extract requirements]
    I --> A[assess_clarity<br/>LLM + deterministic checks]
    A -- unclear --> C[clarify<br/>interrupt&#40;&#41; · human answers]
    C --> A
    A -- clear / assumptions set --> P[search_planner<br/>LLM: SearchPlan]
    P --> AP[approve_plan<br/>optional 2nd interrupt]
    AP --> F[fetch_postings<br/>LLM bound to @tool search_adzuna_jobs]
    F -- auth failure --> B
    F --> D[dedupe_filter<br/>dedup in code · relevance by LLM]
    D --> E{evidence_check}
    E -- too few & retries < 2 --> BR[broaden_search]
    BR --> F
    E -- enough, or retries used --> X[[analyze_batch × N<br/>parallel via Send]]
    X --> AG[aggregate_results<br/>pure Python statistics]
    E -- zero postings --> AG
    AG --> B[generate_brief<br/>Pydantic brief + Markdown]
    B --> Z([END])
```

| Layer | Files | Rule |
|---|---|---|
| Orchestration | `graph.py`, `nodes.py`, `state.py` | Routing decisions live in the graph (conditional edges), nodes stay thin |
| External I/O | `adzuna.py` | httpx client, pagination, timeouts, 429 `Retry-After`, exponential backoff, response validation |
| Business logic | `analysis.py`, `brief.py` | **All numbers come from here**: salary normalisation, percentiles, dedup, skill counts, confidence, outlook |
| LLM | `llm.py`, `prompts.py`, `schemas.py` | LLM does semantic work only (extraction, relevance, phrasing) via Pydantic structured output |

### State fields (`state.py`)
`request` (original text, never mutated) · `requirements` (typed intake) · `clarity` (drives route #1) · `clarifications`
+ `clarification_rounds` + `force_proceed` (Q&A history, loop bound, vague-answer exit) · `search_plan` (mutated by broaden)
· `raw_postings` (accumulates across retries) · `relevance_cache` (never re-classify) · `postings` (deduped + relevant =
evidence set) · `retry_count` (cap 2) · `evidence_sufficient` (drives route #2) · `batch_results` (append-only reducer for
parallel branches) · `stats` (deterministic) · `warnings` / `errors` / `assumptions` (append-only, surface in the brief) ·
`fatal_error` · `brief` / `brief_markdown`.

### Human-in-the-loop
`clarify` calls `interrupt({...questions})`. The checkpointer (`InMemorySaver`) saves state under a unique `thread_id`.
The caller resumes with `graph.invoke(Command(resume=answers), same_config)`; the node re-runs and `interrupt()` returns the
answers. Nothing with side effects precedes `interrupt()`. Loop bounds: max 2 clarification rounds, and if answers are
*all vague* ("idk", "any") the graph proceeds immediately using the LLM's stated default assumptions, recorded in the brief.
Clear requests never reach the `clarify` node. An optional second interrupt (`SCOUT_REQUIRE_PLAN_APPROVAL=true`) lets the user
approve or edit the search plan.

### Anti-hallucination and security
- LLM never produces statistics. The narrative step receives computed FACTS; any summary/insight text containing a number
  not present in the facts is **rejected** and replaced by a deterministic template (`brief.numbers_grounded`).
- Extracted skills are accepted only if the skill (or an alias) literally appears in that posting's text.
- Recommended title must be one of the observed titles; confidence tags and outlook label are computed in code.
- Posting text is HTML-stripped, truncated, wrapped in `<posting>` tags, declared untrusted in the system prompt, scanned
  for instruction-like phrases (flagged in the brief), and the LLM can only emit schema-validated structures. Tool args are
  validated (country whitelist, page caps).
- Secrets: env vars only; `AdzunaClient.__repr__` is redacted; logs redact keys; `.env` is git-ignored.

### Confidence thresholds (set and justified)
| Tag | Rule | Why |
|---|---|---|
| High | ≥ 30 supporting postings | With ~30 observations a median/proportion is stable enough to share (CLT rule of thumb) |
| Medium | 10-29 | Direction is usually right, uncertainty material: share with a caveat |
| Low | < 10 | Anecdotal / directional only |
Downgrades by one level: salary band whose p75/p25 > 2.0 (mixed evidence), skills insight when > 20 % of analysis batches failed.

### Hiring outlook heuristic
Counts three demand signals: ≥ 15 distinct employers (with ≥ 30 relevant postings), ≥ 60 % of dated postings under 30 days
old, ≥ 3 skills required by a majority of postings. 0-1 → Favourable, 2 → Competitive, 3 → Hard to fill. Under 10 relevant
postings the label defaults to Competitive with an explicit "low-confidence, not a finding" reason. Thresholds are
judgement calls, documented in `brief.py`, and are **not** validated against hiring outcomes.

### Salary handling
Explicit pay only; Adzuna-*predicted* salaries are excluded and counted separately. Hourly-looking values are annualised
×2080 and flagged; values outside plausibility bounds, min > max, or ≤ 0 are "inconsistent" and excluded. One currency per
report (the requested one, else the most common); other currencies are excluded, **never converted** (no invented FX).
Bands need ≥ 3 postings.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # fill ADZUNA_APP_ID/KEY (free: developer.adzuna.com) and NVIDIA_API_KEY (or ANTHROPIC_API_KEY / OPENAI_API_KEY)
```
Required env vars: `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `LLM_PROVIDER` (`anthropic`|`openai`|`nvidia`), `LLM_MODEL`, and the provider key.
Optional: `LLM_FALLBACK_MODEL` (tried if the primary returns malformed output), `SCOUT_BATCH_SIZE`, `SCOUT_MIN_RELEVANT`,
`SCOUT_REQUIRE_PLAN_APPROVAL`, `SCOUT_MAX_CLARIFICATION_ROUNDS`, `SCOUT_LOG_LEVEL`, `NVIDIA_API_BASE` (for custom NVIDIA API endpoint).
Verify `LLM_MODEL` is a model your key can use.

## Run
```bash
streamlit run app.py                                   # UI (toggle "Offline demo" to try it with SYNTHETIC data, no keys)
python -m talent_scout.cli "Data Analyst, Bangalore" --out samples/real_data_analyst_bangalore
python -m talent_scout.cli "Engineer, Texas" --out samples/real_ambiguous_engineer_texas   # prompts for answers
docker build -t talent-scout . && docker run --env-file .env -p 8501:8501 talent-scout
```

## Tests
```bash
pytest -q                 # mocked + unit tests, no network, no paid calls
ADZUNA_APP_ID=... ADZUNA_APP_KEY=... NVIDIA_API_KEY=... pytest tests/test_real_integration.py   # real APIs, auto-skipped otherwise
```
`RuleBasedLLM` / `SyntheticAdzunaClient` (`talent_scout/testing/fakes.py`) are injected through `Deps`; they make the *graph
and statistics* testable but say nothing about real-LLM quality.

## Samples
`samples/synthetic_*`: generated through the real graph with synthetic fixtures (labelled SYNTHETIC; **not market evidence**).
**Real samples (`Data Analyst, Bangalore` and `Engineer, Texas`) must be generated with your own keys**; see Run above.
Commit them under `samples/` before submitting.

## Deployment
Any container host (Streamlit Community Cloud, Render, Fly.io, Cloud Run): build the Dockerfile, set the env vars as secrets.
`InMemorySaver` is per-process: run **one** instance (or swap in `langgraph-checkpoint-postgres`/sqlite) if you scale out.

## Known limitations
- Adzuna descriptions are often truncated → skill counts under-count; coverage varies by country/role.
- Relevance is LLM-judged from titles + employer + location only; seniority/work-arrangement are soft signals.
- Salary statistics use each posting's range midpoint (annualised); percentiles are across postings, not across people.
- No FX conversion; mixed-currency markets report the dominant currency only.
- Outlook thresholds are heuristic; posting counts ≠ market size; Adzuna's `count` is unfiltered.
- `InMemorySaver` loses paused threads on restart.
- Not yet validated against the live Adzuna/LLM APIs in the build environment (no credentials/network to Adzuna there).
