# Talent Market Scout

Talent Market Scout turns a short hiring request—such as **“Data Analyst, Bangalore”**—into an evidence-backed snapshot of public job postings. It uses a LangGraph workflow, an LLM for language tasks, and keyless public job feeds from [Himalayas](https://himalayas.app/docs/remote-jobs-api) and [Remotive](https://github.com/remotive-com/remote-jobs-api).

The report summarizes observed postings, skills, supported salary data, source links, and a cautious hiring-outlook heuristic. It is designed to help a person explore a market—not to make hiring decisions or claim to measure the full labor market.

> **Interpret the evidence carefully:** postings represent observed employer demand, not candidate supply. The sample is capped and remote-focused; it is not the size of the market. The hiring outlook is a heuristic, not a measure of talent scarcity or time-to-hire.

## At a glance

- **Human-in-the-loop:** asks follow-up questions when a request is unclear; search-plan approval can also be enabled.
- **Evidence-first:** computes statistics in Python and grounds narrative claims in those computed facts.
- **Resilient by design:** bounds clarification and search loops, surfaces warnings, and uses limited deterministic fallbacks.
- **Easy to try:** run the Streamlit app, use the interactive CLI, or explore synthetic offline demo data.

## How it works

```mermaid
flowchart TD
    A([Hiring request]) --> B[Intake and assess clarity]
    B -->|Needs detail| C{{Pause for human clarification}}
    C --> B
    B -->|Clear or assumptions recorded| D[Create search plan]
    D --> E{{Optional plan approval}}
    E --> F[Fetch Himalayas and Remotive postings]
    F -->|Both feeds unavailable| J[Generate caveated brief]
    F -->|At least one feed responds| G[Deduplicate and assess relevance]
    G --> H{Enough relevant postings?}
    H -->|No, retries remain| I[Broaden date range and titles]
    I --> F
    H -->|Yes, or retry limit reached| K[Analyze posting batches]
    H -->|No postings| L[Aggregate available evidence]
    K --> L
    L --> M[Compute statistics and hiring outlook]
    M --> N[Generate fact-grounded narrative]
    N --> O([Brief with sources and limitations])
    J --> O
```

### Architecture

The graph coordinates the workflow; specialized modules keep network access, analysis, and presentation separate.

| Responsibility | Main files | What happens there |
|---|---|---|
| Workflow and state | [`graph.py`](talent_scout/graph.py), [`nodes.py`](talent_scout/nodes.py), [`state.py`](talent_scout/state.py) | LangGraph nodes and conditional routes; bounded clarification and search loops; shared run state |
| User entry points | [`app.py`](app.py), [`cli.py`](talent_scout/cli.py), [`runner.py`](talent_scout/runner.py) | Streamlit UI, interactive command line, and start/resume helper |
| Public data | [`public_jobs.py`](talent_scout/public_jobs.py) | Himalayas and Remotive requests, validation, retries, pagination, and an in-memory Remotive cache |
| Market calculations | [`analysis.py`](talent_scout/analysis.py), [`brief.py`](talent_scout/brief.py) | Deduplication, salary normalization, statistics, confidence, outlook, facts, and Markdown rendering |
| LLM integration | [`llm.py`](talent_scout/llm.py), [`prompts.py`](talent_scout/prompts.py), [`schemas.py`](talent_scout/schemas.py) | Provider setup, structured prompts and outputs, and typed data models |
| Test doubles | [`fakes.py`](talent_scout/testing/fakes.py) | Rule-based LLM and synthetic job client for offline tests and demos |

**Design boundary:** the LLM handles language-oriented work such as extracting requirements, judging posting relevance, and writing a summary. Python code computes counts, salary statistics, confidence tags, and the outlook label.

### Human-in-the-loop

When a request is missing important details, the graph pauses at a LangGraph `interrupt()` and saves its state under a thread ID. The CLI prompts for answers; the UI presents the questions. Once the person responds, the same thread resumes. Clear requests skip this step.

```mermaid
sequenceDiagram
    actor Person
    participant UI as CLI or Streamlit
    participant Runner as ScoutRunner
    participant Graph as LangGraph
    Person->>UI: Submit hiring request
    UI->>Runner: Start run with a new thread ID
    Runner->>Graph: Execute graph
    Graph-->>Runner: Pause with clarification questions
    Runner-->>UI: Return questions and thread ID
    UI-->>Person: Ask for missing details
    Person->>UI: Provide answers
    UI->>Runner: Resume the same thread
    Runner->>Graph: Continue from checkpoint
    Graph-->>UI: Return brief, warnings, and sources
```

Clarification is capped at two rounds by default. If answers remain vague, the workflow proceeds with explicit assumptions rather than looping indefinitely. Set `SCOUT_REQUIRE_PLAN_APPROVAL=true` to add a second pause where a person can review or edit the search plan before fetching postings.

The default checkpointer is `InMemorySaver`: it preserves a paused run across UI reruns in the same process, but not across process restarts. A deployment that needs durable pauses should use a persistent LangGraph checkpointer.

## Evidence, safeguards, and interpretation

- **Grounded narrative:** the summary receives computed facts. If generated narrative includes a number not supported by those facts, it is rejected in favor of a deterministic template.
- **Skills tied to postings:** extracted skills are kept only when the skill or a recognized alias appears in that posting's text.
- **Observed titles:** recommended titles must occur in the analyzed postings. Confidence and outlook labels are calculated in code.
- **Untrusted posting content:** descriptions are cleaned and bounded, treated as untrusted input in prompts, and checked for instruction-like text. Structured outputs and job-search tool arguments are validated.
- **Source traceability:** reports include original listing links and source names. Remotive's full feed is cached in memory for six hours.
- **Remote-only coverage:** location on these feeds indicates candidate eligibility, not demand for jobs based in a local office. On-site and hybrid roles are not represented.
- **No unsupported salary parsing:** supported structured Himalayas pay is normalized and annualized. Remotive free-text salary values are excluded from salary statistics; there is no currency conversion.

### Confidence and hiring outlook

| Confidence | Supporting postings | Interpretation |
|---|---:|---|
| High | 30 or more | More stable directional evidence, though still limited by feed coverage |
| Medium | 10–29 | Useful direction with material uncertainty |
| Low | Fewer than 10 | Anecdotal; interpret cautiously |

Confidence can be downgraded for unusually wide salary bands or failed analysis batches. These thresholds are practical judgment calls, not statistical guarantees.

The hiring outlook combines three signals: a threshold for distinct employers and relevant postings, the share of dated postings published within 30 days, and whether several skills are required by a majority of postings. Zero or one signal maps to **Favourable**, two to **Competitive**, and three to **Hard to fill**. With fewer than 10 relevant postings, it defaults to **Competitive** with a low-confidence explanation. These thresholds have not been validated against hiring outcomes.

## Failure modes and graceful degradation

| What can go wrong | What the application does | How to interpret or respond |
|---|---|---|
| The request is unclear | Pauses for up to two clarification rounds; if still unclear, records assumptions and continues | Give a specific role and target location for the most useful search |
| One job feed is unavailable | Uses the other feed and adds an incomplete-coverage warning | Treat the sample as partial |
| Both job feeds are unavailable | Produces a brief that explicitly says it contains no market evidence | Check network access and try again later; do not treat the brief as findings |
| Few relevant postings are found | Broadens the date range and title variants up to two times, then reports directional results | A small sample is not evidence that no market exists |
| The primary LLM output is invalid or fails | Retries structured output and optionally tries `LLM_FALLBACK_MODEL`; selected steps have deterministic fallbacks and warnings | Some narrative or skill detail may be absent or less complete |
| A job posting is malformed or contains suspicious instructions | Skips malformed records; flags instruction-like content and treats it as data | Review the report's warnings and linked source listings |
| The process restarts during a pause | The default in-memory checkpoint is lost | Start a new run; use a persistent checkpointer for restart-safe workflows |
| A provider key or model is misconfigured | LLM client setup or requests fail; some stages may fall back, while others may not complete | Verify the provider, model access, and environment variable names below |

Warnings, assumptions, and limitations are carried into the generated brief so degraded runs are not presented as complete results.

## Get started

### Requirements

- Python **3.11 or newer**
- [`uv`](https://docs.astral.sh/uv/)
- An API key for the selected LLM provider
- Network access to the selected LLM provider and public job feeds

The job feeds do not require credentials. `uv.lock` records the resolved Python dependencies.

### Install

```bash
uv sync --locked
cp .env.example .env
```

Edit `.env` and set the variables for your chosen provider. The default configuration uses NVIDIA:

```dotenv
LLM_PROVIDER=nvidia
LLM_MODEL=nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_API_KEY=your-key
```

Provider options are `nvidia`, `openai`, and `anthropic`. Set the matching credential: `NVIDIA_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`. Keep `.env` private; do not commit secrets. Check that the selected model is available to your account.

For NVIDIA, the default API base is `https://integrate.api.nvidia.com/v1`; set `NVIDIA_API_BASE` only when using a different compatible endpoint. The default Nemotron endpoint uses function calling for structured outputs.

### Run the app or CLI

```bash
# Streamlit interface
uv run streamlit run app.py

# Interactive CLI; prompts for clarification when needed
uv run python -m talent_scout.cli "Data Analyst, Bangalore"

# Save machine-readable and Markdown reports under the chosen directory
uv run python -m talent_scout.cli "Data Analyst, Bangalore" --out samples/data_analyst_bangalore

# Offline demo with synthetic data (not market evidence)
SCOUT_OFFLINE_DEMO=1 uv run streamlit run app.py
```

The UI also has an **Offline demo** toggle. Synthetic demo data is clearly labeled and must not be interpreted as real market evidence.

### Configuration

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | LLM provider: `nvidia`, `openai`, or `anthropic` | `nvidia` |
| `LLM_MODEL` | Model name supported by the selected provider | `nvidia/nemotron-3-ultra-550b-a55b` |
| `LLM_FALLBACK_MODEL` | Optional second model tried if structured output fails | unset |
| `NVIDIA_API_KEY` | Required when using NVIDIA | unset |
| `OPENAI_API_KEY` | Required when using OpenAI | unset |
| `ANTHROPIC_API_KEY` | Required when using Anthropic | unset |
| `NVIDIA_API_BASE` | Optional NVIDIA-compatible API base URL | `https://integrate.api.nvidia.com/v1` |
| `SCOUT_BATCH_SIZE` | Postings analyzed in each batch | `40` |
| `SCOUT_MIN_RELEVANT` | Relevant-posting threshold for sufficient evidence | `15` |
| `SCOUT_REQUIRE_PLAN_APPROVAL` | Pause for human review of the search plan | `false` |
| `SCOUT_MAX_CLARIFICATION_ROUNDS` | Maximum clarification rounds | `2` |
| `SCOUT_LOG_LEVEL` | Logging verbosity | `INFO` |

### Docker

```bash
docker build -t talent-scout .
docker run --env-file .env -p 8501:8501 talent-scout
```

The image exposes the Streamlit app on port `8501`. Inject secrets at runtime; they are not baked into the image.

## Reports and samples

The CLI can write `brief.json`, `brief.md`, and—when clarification took place—`clarifications.json` to the directory passed to `--out`. Reports include source links, counts at key processing stages, warnings, assumptions, and limitations.

Synthetic samples and the offline demo are for illustrating application behavior only. Generate any real-data report with your own provider credentials and access to the public feeds.

## Tests

```bash
# Unit and mocked end-to-end tests; no live API or paid LLM calls
uv run pytest -q

# Optional live public-feed integration test
SCOUT_RUN_REAL_API_TESTS=1 uv run pytest tests/test_real_integration.py -q
```

The live LLM integration test also requires a provider credential in the environment. Tests using `RuleBasedLLM` and `SyntheticJobsClient` verify graph behavior and calculations; they do not measure real-model quality.

## Deployment notes

The app can run on a container host such as Streamlit Community Cloud, Render, Fly.io, or Cloud Run. Configure provider credentials as host-managed secrets. The default in-memory checkpointer is suitable for a single process and non-durable sessions; for multiple workers or restart-safe pauses, configure a persistent checkpointer such as LangGraph's Postgres or SQLite checkpointer.

## What's next

Potential improvements, in suggested order:

1. **Durable runs:** add a persistent checkpointer and clear retention policies for paused conversations.
2. **Broader coverage:** add carefully validated sources for on-site and hybrid roles, while preserving source-level provenance.
3. **Measure quality:** evaluate relevance and extracted skills against a reviewed dataset; calibrate confidence and outlook thresholds against observed outcomes.
4. **Better freshness and reproducibility:** record retrieval timestamps and support repeatable snapshots of the source data used in a report.
5. **Operational visibility:** add structured metrics for feed availability, LLM fallbacks, and low-evidence runs.

These are roadmap ideas, not existing capabilities.
