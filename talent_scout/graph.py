"""Graph wiring. START → intake → assess_clarity ⇢ (clarify ↺) → search_planner → approve_plan → fetch_postings
→ dedupe_filter → evidence_check ⇢ (broaden_search ↺ fetch, max 2) → analyze_batch×N (Send) → aggregate_results
→ generate_brief → END."""
from __future__ import annotations

from functools import partial

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as N
from .llm import Deps
from .state import ScoutState


def build_graph(deps: Deps, checkpointer=None):
    g = StateGraph(ScoutState)
    for name in ("intake", "assess_clarity", "clarify", "search_planner", "approve_plan", "fetch_postings",
                 "dedupe_filter", "evidence_check", "broaden_search", "analyze_batch", "aggregate_results",
                 "generate_brief"):
        g.add_node(name, partial(getattr(N, name), deps=deps))
    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges("assess_clarity", N.route_clarity, {"clarify": "clarify", "search_planner": "search_planner"})
    g.add_edge("clarify", "assess_clarity")                      # bounded loop (rounds cap + vague-answer exit)
    g.add_edge("search_planner", "approve_plan")
    g.add_edge("approve_plan", "fetch_postings")
    g.add_conditional_edges("fetch_postings", N.route_after_fetch,
                            {"generate_brief": "generate_brief", "dedupe_filter": "dedupe_filter"})
    g.add_edge("dedupe_filter", "evidence_check")
    g.add_conditional_edges("evidence_check", partial(N.route_after_evidence, deps=deps),
                            ["broaden_search", "generate_brief", "aggregate_results", "analyze_batch"])
    g.add_edge("broaden_search", "fetch_postings")               # bounded loop (retry_count < 2)
    g.add_edge("analyze_batch", "aggregate_results")
    g.add_edge("aggregate_results", "generate_brief")
    g.add_edge("generate_brief", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
