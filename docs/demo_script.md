# Demo walkthrough (2-3 min)

**0:00** Show README architecture diagram. "Twelve nodes; two decisions are conditional edges; all loops are bounded."
**0:25** Open `state.py`: walk three groups of fields (clarification, retrieval, analysis) and the append-only reducers.
**0:50** Open `nodes.py::clarify`: `interrupt()` is the first statement; explain checkpoint + `thread_id` + resume with `Command`.
**1:10** Run `streamlit run app.py`. Enter **"Engineer, Texas"** → UI shows the graph's questions → answer "Software Engineer" / "Houston" → progress list shows same thread resuming.
**1:50** Show the brief: confidence tags, salary band, outlook with the "heuristic, not scarcity" caption, source table, JSON/MD download.
**2:15** Open `brief.py::numbers_grounded` and `analysis.py::normalize_salary`: "LLM phrases, code computes."
**2:40** Run `pytest -q`; mention mocked vs real-API tests. Close with limitations (truncated descriptions, heuristic outlook).
