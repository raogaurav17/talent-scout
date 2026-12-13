"""Typed LangGraph state. Values are JSON-friendly dicts (Pydantic dumps) so any checkpointer can serialise them.

Fields annotated with a reducer (operator.add) are append-only and safe for parallel Send branches.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    # --- intake / clarification
    request: str                      # original natural-language request (never mutated)
    requirements: dict                # HiringRequirements dump: role, location, country, seniority, ...
    clarity: dict                     # latest ClarityAssessment dump (drives the clarify-or-skip route)
    clarifications: list[dict]        # [{question, answer}] gathered via interrupt()
    clarification_rounds: int         # bounds the clarify loop
    force_proceed: bool               # True after a vague answer / round cap: proceed with assumptions
    # --- planning & retrieval
    search_plan: dict                 # SearchPlan dump (titles, location, days, target); mutated on broaden
    raw_postings: list[dict]          # every posting retrieved so far (pre-dedup), across retries
    api_total_matches: int            # Adzuna's own (unfiltered) match count; NOT our market size
    retrieved_total: int              # count before dedup
    duplicates_removed: int
    deduped_count: int
    relevance_cache: dict             # {posting_id: bool}; avoids re-classifying on retries
    postings: list[dict]              # deduplicated AND relevant postings (the evidence set)
    retry_count: int                  # broaden retries used; hard cap = 2
    evidence_sufficient: bool
    # --- analysis
    batch_results: Annotated[list[dict], operator.add]   # per-batch extractions (parallel Send branches)
    stats: dict                       # MarketStats dump (deterministic numbers only)
    # --- diagnostics & output
    warnings: Annotated[list[str], operator.add]         # non-fatal problems surfaced in the brief
    errors: Annotated[list[str], operator.add]           # failures that degraded the run
    assumptions: Annotated[list[str], operator.add]      # assumptions made on the user's behalf
    fatal_error: str                  # e.g. API auth failure; routes straight to a degraded brief
    brief: dict                       # MarketBrief dump (final structured output)
    brief_markdown: str               # readable rendering of the brief
