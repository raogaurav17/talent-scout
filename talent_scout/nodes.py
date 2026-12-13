"""LangGraph node functions. Orchestration only: heavy logic lives in analysis.py / brief.py / adzuna.py."""
from __future__ import annotations

import math
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from . import prompts as P
from .adzuna import SUPPORTED_COUNTRIES, AdzunaAuthError, make_adzuna_tool
from .analysis import compute_market_stats, dedupe_postings, normalize_skill, skill_in_text
from .brief import assemble_brief, build_facts, compute_outlook
from .llm import Deps, StructuredOutputError
from .logging_setup import log_event
from .schemas import (QA, BatchExtraction, BriefNarrative, ClarityAssessment, HiringRequirements, JobPosting, MarketStats,
                      RelevanceResult, RunNotes, SearchPlan, SourceRef, TitleSuggestions)

COUNTRY_HINTS = {"india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "hyderabad": "in",
                 "pune": "in", "chennai": "in", "texas": "us", "california": "us", "new york": "us", "usa": "us",
                 "united states": "us", "london": "gb", "uk": "gb", "united kingdom": "gb", "canada": "ca",
                 "toronto": "ca", "australia": "au", "sydney": "au", "germany": "de", "berlin": "de", "singapore": "sg"}
VAGUE = {"any", "anything", "whatever", "idk", "i dont know", "dont know", "not sure", "no preference", "either",
         "all", "skip", "n/a", "na", "?", "you decide", "up to you", "doesnt matter", "whichever", "no idea", "none"}


def infer_country(location: str) -> str:
    loc = location.lower()
    for k, v in COUNTRY_HINTS.items():
        if k in loc:
            return v
    return ""


def is_vague(answer: str) -> bool:
    t = re.sub(r"[^a-z0-9?/ ]", "", (answer or "").lower()).strip()
    return len(t) < 2 or t in VAGUE


# ---------------------------------------------------------------- 1. intake
def intake(state, deps: Deps):
    text = state["request"].strip()
    try:
        req = deps.structured(HiringRequirements, [SystemMessage(P.INTAKE_SYSTEM), HumanMessage(f"Hiring request:\n{text}")])
        warns = []
    except StructuredOutputError as e:
        req = HiringRequirements(role=text[:80], location="")
        warns = [f"Could not parse the request automatically ({e}); asking the user for details."]
    if req.country_code not in SUPPORTED_COUNTRIES:
        req.country_code = infer_country(req.location)
    log_event("intake", role=req.role, location=req.location)
    return {"requirements": req.model_dump(), "warnings": warns, "clarifications": [], "clarification_rounds": 0,
            "force_proceed": False, "retry_count": 0, "raw_postings": [], "relevance_cache": {}}


# ---------------------------------------------------------------- 2. assess clarity (routing decision #1)
def assess_clarity(state, deps: Deps):
    req = HiringRequirements(**state["requirements"])
    rounds = state.get("clarification_rounds", 0)
    missing = []
    if not req.role.strip():
        missing.append("Which role are you hiring for?")
    if not req.location.strip():
        missing.append("Which city, state or country should I search in?")
    qa = "\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in state.get("clarifications", []))
    try:
        ca = deps.structured(ClarityAssessment, [SystemMessage(P.CLARITY_SYSTEM), HumanMessage(
            f"Original request: {state['request']}\nExtracted: {req.model_dump_json()}\n"
            f"Clarifications so far:\n{qa or 'none'}")])
    except StructuredOutputError:
        ca = ClarityAssessment(is_clear=not missing)
    if missing:
        ca.is_clear, ca.questions = False, (missing + ca.questions)[:3]
    if not ca.is_clear and not ca.questions:
        ca.questions = ["Could you describe the role and the location you want to hire in?"]
    out: dict = {}
    proceed = ca.is_clear
    if not ca.is_clear and (state.get("force_proceed") or rounds >= deps.settings.max_clarification_rounds):
        proceed = True  # bounded: never loop forever; carry on with explicit assumptions
        notes = ca.default_assumptions or [f"Used the literal request ('{req.role}' in '{req.location}') without further clarification."]
        out["assumptions"] = [f"Proceeded without full clarification: {a}" for a in notes]
    log_event("assess_clarity", clear=ca.is_clear, proceed=proceed, rounds=rounds)
    out["clarity"] = {**ca.model_dump(), "proceed": proceed}
    return out


def route_clarity(state) -> str:
    c = state["clarity"]
    return "search_planner" if (c["is_clear"] or c.get("proceed")) else "clarify"


# ---------------------------------------------------------------- 3. clarify (human-in-the-loop)
def _normalize_answers(qs: list[str], ans) -> list[str]:
    if isinstance(ans, dict):
        vals = [str(ans.get(q, "")) for q in qs]
        if not any(vals) and ans:
            vals = [str(v) for v in ans.values()]
    elif isinstance(ans, (list, tuple)):
        vals = [str(a) for a in ans]
    else:
        vals = [str(ans or "")]
    return (vals + [""] * len(qs))[: len(qs)]


def clarify(state, deps: Deps):
    qs = state["clarity"]["questions"][:3]
    rounds = state.get("clarification_rounds", 0)
    # interrupt() pauses the graph and checkpoints. On resume this node re-executes from the top and
    # interrupt() returns the value passed via Command(resume=...). Nothing with side effects runs before it.
    answer = interrupt({"type": "clarification", "round": rounds + 1, "questions": qs,
                        "assumptions_if_skipped": state["clarity"].get("default_assumptions", [])})
    answers = _normalize_answers(qs, answer)
    history = list(state.get("clarifications", [])) + [
        QA(question=q, answer=a or "(no answer)").model_dump() for q, a in zip(qs, answers)]
    vague = all(is_vague(a) for a in answers)
    req = HiringRequirements(**state["requirements"])
    qa_text = "\n".join(f"Q: {h['question']}\nA: {h['answer']}" for h in history)
    warns = []
    try:
        req = deps.structured(HiringRequirements, [SystemMessage(P.REFINE_SYSTEM), HumanMessage(
            f"Original request: {state['request']}\nCurrent requirements: {req.model_dump_json()}\n"
            f"Clarifying answers:\n{qa_text}")])
        if req.country_code not in SUPPORTED_COUNTRIES:
            req.country_code = infer_country(req.location) or HiringRequirements(**state["requirements"]).country_code
    except StructuredOutputError:
        warns.append("Could not merge clarifying answers automatically; kept original requirements.")
    out = {"requirements": req.model_dump(), "clarifications": history, "clarification_rounds": rounds + 1,
           "force_proceed": vague, "warnings": warns}
    if vague:
        out["warnings"] = warns + ["Clarifying answers were vague; proceeding with stated assumptions."]
    return out


# ---------------------------------------------------------------- 4. search planning
def search_planner(state, deps: Deps):
    req = HiringRequirements(**state["requirements"])
    warns, assumptions = [], []
    try:
        plan = deps.structured(SearchPlan, [SystemMessage(P.PLAN_SYSTEM), HumanMessage(
            f"Requirements: {req.model_dump_json()}\nUser request: {state['request']}")])
    except StructuredOutputError:
        plan = SearchPlan(title_variants=[req.role or state["request"][:60]], location=req.location,
                          country_code=req.country_code or "us")
        warns.append("Search plan generation failed validation; used a minimal plan from the requirements.")
    cc = next((c for c in (req.country_code, plan.country_code.lower()) if c in SUPPORTED_COUNTRIES), "")
    if not cc:
        cc = "us"
        assumptions.append("Country could not be determined; defaulted to the United States.")
    titles = list(plan.title_variants)
    if req.role and req.role.lower() not in {t.lower() for t in titles}:
        titles.insert(0, req.role)  # always keep the user's own wording
    plan = plan.model_copy(update={"title_variants": titles[:6], "country_code": cc,
                                   "location": plan.location or req.location})
    log_event("search_plan", titles=plan.title_variants, days=plan.max_days_old, target=plan.target_postings)
    return {"search_plan": plan.model_dump(), "warnings": warns, "assumptions": assumptions}


def approve_plan(state, deps: Deps):
    """Optional second interrupt (SCOUT_REQUIRE_PLAN_APPROVAL=true): user approves or edits the plan."""
    if not deps.settings.require_plan_approval:
        return {}
    decision = interrupt({"type": "plan_approval", "plan": state["search_plan"]})
    if isinstance(decision, dict) and isinstance(decision.get("plan"), dict):
        try:
            plan = SearchPlan(**{**state["search_plan"], **decision["plan"]})
            return {"search_plan": plan.model_dump(), "assumptions": ["User edited the search plan before fetching."]}
        except Exception:
            return {"warnings": ["Edited search plan was invalid; kept the original plan."]}
    return {}


# ---------------------------------------------------------------- 5. tool calling
def fetch_postings(state, deps: Deps):
    plan = SearchPlan(**state["search_plan"])
    s = deps.settings
    tool = make_adzuna_tool(deps.adzuna)
    pages = max(1, min(s.max_pages_per_call, math.ceil(plan.target_postings / (50 * len(plan.title_variants))) + 1))
    lines = [f"LOCATION: {plan.location}", f"COUNTRY: {plan.country_code}", f"MAX_DAYS_OLD: {plan.max_days_old}",
             f"TARGET_POSTINGS: {plan.target_postings}", f"MAX_PAGES: {pages}",
             f"DISTANCE_KM: {plan.distance_km or 'none'}"] + [f"TITLE_VARIANT: {t}" for t in plan.title_variants]
    warns: list[str] = []
    calls = []
    try:
        ai = deps.llm.bind_tools([tool]).invoke([SystemMessage(P.FETCH_SYSTEM), HumanMessage("\n".join(lines))])
        calls = list(getattr(ai, "tool_calls", []) or [])
    except Exception as e:
        warns.append(f"Model tool-call step failed ({type(e).__name__}).")
    if not calls:
        warns.append("Model made no usable tool call; fell back to calling the tool directly from the search plan.")
        calls = [{"name": tool.name, "args": {"what": t, "where": plan.location, "country": plan.country_code,
                                              "max_days_old": plan.max_days_old, "max_pages": pages,
                                              "distance_km": plan.distance_km}} for t in plan.title_variants]
    new, totals, fatal = [], [], ""
    for call in calls[: s.max_tool_calls_per_round]:
        if call.get("name") != tool.name:
            warns.append(f"Ignored call to unknown tool '{call.get('name')}'.")
            continue
        args = {k: v for k, v in dict(call.get("args", {})).items() if v is not None}
        if str(args.get("country", "")).lower() not in SUPPORTED_COUNTRIES:
            args["country"] = plan.country_code
        args["max_pages"] = min(int(args.get("max_pages", 1) or 1), s.max_pages_per_call)
        args.setdefault("where", plan.location)
        try:
            out = tool.invoke(args)
        except AdzunaAuthError as e:
            fatal = str(e)
            break
        except Exception as e:
            warns.append(f"Search '{args.get('what')}' failed: {type(e).__name__}: {str(e)[:120]}")
            continue
        new += out["postings"]
        warns += out["notes"]
        if out["skipped_malformed"]:
            warns.append(f"Skipped {out['skipped_malformed']} malformed posting(s) from '{args.get('what')}'.")
        if out["total_matches"] is not None:
            totals.append(out["total_matches"])
    log_event("fetch", calls=len(calls), new=len(new), fatal=bool(fatal))
    res = {"raw_postings": list(state.get("raw_postings", [])) + new, "retrieved_total": len(state.get("raw_postings", [])) + len(new),
           "warnings": warns}
    if totals:
        res["api_total_matches"] = max(totals)  # largest single-query count; unfiltered and not our market size
    if fatal:
        res["fatal_error"] = fatal
        res["errors"] = [f"Jobs API unavailable: {fatal}"]
    return res


def route_after_fetch(state) -> str:
    return "generate_brief" if state.get("fatal_error") else "dedupe_filter"


# ---------------------------------------------------------------- 6. dedupe + relevance filter
def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#]+", s.lower()) if t not in {"the", "a", "of", "and", "for", "in"}}


def heuristic_relevant(p: JobPosting, variants: list[str]) -> bool:
    tt = _tokens(p.title)
    return any(v.lower() in p.title.lower() or (len(_tokens(v)) and len(tt & _tokens(v)) / len(_tokens(v)) >= 0.6)
               for v in variants)


def dedupe_filter(state, deps: Deps):
    req = HiringRequirements(**state["requirements"])
    plan = SearchPlan(**state["search_plan"])
    raw = [JobPosting(**d) for d in state.get("raw_postings", [])]
    unique, removed = dedupe_postings(raw)
    cache = dict(state.get("relevance_cache", {}))
    todo = [p for p in unique if p.id not in cache]
    warns = []
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        ids = {p.id for p in chunk}
        try:
            res = deps.structured(RelevanceResult, [SystemMessage(P.RELEVANCE_SYSTEM), HumanMessage(
                f"Hiring request: role={req.role}; seniority={req.seniority or 'any'}; location={req.location}\n"
                f"Acceptable title variants: {', '.join(plan.title_variants)}\n\nPOSTINGS:\n" +
                "\n".join(P.compact_line(p.model_dump(mode="json")) for p in chunk))])
            keep = set(res.relevant_ids) & ids
        except StructuredOutputError:
            keep = {p.id for p in chunk if heuristic_relevant(p, plan.title_variants)}
            warns.append("LLM relevance filter failed for a chunk; used title-matching heuristic.")
        for p in chunk:
            cache[p.id] = p.id in keep
    relevant = [p for p in unique if cache.get(p.id)]
    inj = sum(p.injection_flag for p in relevant)
    if inj:
        warns.append(f"{inj} posting(s) contained instruction-like text; treated strictly as data.")
    log_event("dedupe_filter", raw=len(raw), unique=len(unique), relevant=len(relevant))
    return {"postings": [p.model_dump(mode="json") for p in relevant], "relevance_cache": cache,
            "duplicates_removed": removed, "deduped_count": len(unique), "warnings": warns}


# ---------------------------------------------------------------- 7. evidence check (routing decision #2)
def evidence_check(state, deps: Deps):
    n = len(state.get("postings", []))
    ok = n >= deps.settings.min_relevant
    out = {"evidence_sufficient": ok}
    if not ok and state.get("retry_count", 0) >= deps.settings.max_broaden_retries:
        out["warnings"] = [f"Search retries exhausted: only {n} relevant postings (wanted >= {deps.settings.min_relevant}). "
                           f"Findings are directional."]
    return out


def route_after_evidence(state, deps: Deps):
    if state.get("fatal_error"):
        return "generate_brief"
    if not state["evidence_sufficient"] and state.get("retry_count", 0) < deps.settings.max_broaden_retries:
        return "broaden_search"
    posts = state.get("postings", [])
    if not posts:
        return "aggregate_results"
    size = deps.settings.batch_size
    return [Send("analyze_batch", {"batch_id": i // size, "postings": posts[i:i + size],
                                   "role": state["requirements"].get("role", "")})
            for i in range(0, len(posts), size)]


# ---------------------------------------------------------------- 8. broaden search (bounded loop)
def broaden_search(state, deps: Deps):
    retry = state.get("retry_count", 0) + 1
    req = HiringRequirements(**state["requirements"])
    plan = SearchPlan(**state["search_plan"])
    titles = list(plan.title_variants)
    if retry == 1:
        days = min(365, plan.max_days_old * 3)
        try:
            sug = deps.structured(TitleSuggestions, [SystemMessage(P.BROADEN_SYSTEM), HumanMessage(
                f"Role: {req.role}; seniority: {req.seniority or 'any'}; existing titles: {titles}")])
            titles += [t for t in sug.titles if t.strip() and t.lower() not in {x.lower() for x in titles}][:3]
        except StructuredOutputError:
            pass
        plan = plan.model_copy(update={"max_days_old": days, "title_variants": titles[:6]})
        note = f"Broadening 1/2: date window widened to {days} days; related titles added."
    else:
        plan = plan.model_copy(update={"max_days_old": 365, "distance_km": max(50, (plan.distance_km or 25) * 2)})
        note = "Broadening 2/2: date window widened to 365 days and search radius to at least 50 km."
    log_event("broaden", retry=retry)
    return {"retry_count": retry, "search_plan": plan.model_dump(), "assumptions": [note]}


# ---------------------------------------------------------------- 9. batch analysis (parallel via Send)
def analyze_batch(payload, deps: Deps):
    posts, bid = payload["postings"], payload["batch_id"]
    by = {p["id"]: p for p in posts}
    try:
        out = deps.structured(BatchExtraction, [SystemMessage(P.EXTRACT_SYSTEM), HumanMessage(
            f"Role context: {payload.get('role', '')}\n\n" + "\n".join(P.posting_block(p) for p in posts))])
    except StructuredOutputError as e:
        return {"batch_results": [{"batch_id": bid, "status": "failed", "items": [], "posting_ids": list(by),
                                   "error": str(e)[:200]}],
                "warnings": [f"Analysis batch {bid} failed ({len(posts)} postings skipped for skill extraction)."]}
    items, rejected = {}, 0
    for it in out.items:
        p = by.get(it.posting_id)
        if not p:
            continue
        text = f"{p['title']} {p['description']}"
        good = {normalize_skill(s) for s in it.skills if normalize_skill(s) and skill_in_text(s, text)}
        rejected += len(it.skills) - len(good)
        items[it.posting_id] = sorted(good)
    warns = []
    if len(items) < len(by):
        warns.append(f"Batch {bid}: model returned {len(items)}/{len(by)} postings; the rest are not counted in skill statistics.")
    return {"batch_results": [{"batch_id": bid, "status": "ok", "posting_ids": list(by), "rejected_skills": rejected,
                               "items": [{"posting_id": k, "skills": v} for k, v in items.items()]}], "warnings": warns}


# ---------------------------------------------------------------- 10. aggregate (deterministic)
def aggregate_results(state, deps: Deps):
    req = HiringRequirements(**state["requirements"])
    postings = [JobPosting(**d) for d in state.get("postings", [])]
    extractions: dict[str, list[str]] = {}
    for r in state.get("batch_results", []):
        if r["status"] == "ok":
            for it in r["items"]:
                extractions[it["posting_id"]] = it["skills"]  # keyed by id: re-merging can never double count
    stats = compute_market_stats(postings, extractions, now=deps.now(), preferred_currency=req.currency,
                                 api_total=state.get("api_total_matches"))
    warns = []
    sal = stats.salary
    if req.currency and sal.currency and req.currency != sal.currency:
        warns.append(f"Requested currency {req.currency} has no usable pay data; reported in {sal.currency} (no FX conversion).")
    if sal.n_other_currency:
        warns.append(f"{sal.n_other_currency} salaried posting(s) in another currency were excluded from salary statistics.")
    if sal.n_inconsistent:
        warns.append(f"{sal.n_inconsistent} posting(s) had inconsistent salary values and were excluded.")
    if sal.n_hourly_converted:
        warns.append(f"{sal.n_hourly_converted} apparently hourly salary value(s) were annualised at 2080 hours.")
    return {"stats": stats.model_dump(mode="json"), "warnings": warns}


# ---------------------------------------------------------------- 11. structured brief
LIMITATIONS = [
    "Postings are observed employer demand, not candidate supply; the hiring outlook is an evidence-limited heuristic "
    "and does not measure talent scarcity or time-to-hire.",
    "The analysed postings are a capped sample from Adzuna, not the total number of jobs in the market.",
    "Adzuna descriptions are often truncated snippets, so skill counts are likely under-counts.",
    "Salary statistics use only employer-disclosed pay in a single currency (no FX conversion), annualised.",
]


def generate_brief(state, deps: Deps):
    req = HiringRequirements(**state["requirements"])
    stats = MarketStats(**state["stats"]) if state.get("stats") else MarketStats()
    results = state.get("batch_results", [])
    failed = sum(r["status"] != "ok" for r in results)
    facts = build_facts(stats, skill_failure_ratio=(failed / len(results)) if results else 0.0)
    outlook = compute_outlook(stats)
    cands = [t for t, _ in stats.title_counts]
    narrative = None
    if stats.n_relevant:
        try:
            narrative = deps.structured(BriefNarrative, [SystemMessage(P.NARRATIVE_SYSTEM), HumanMessage(
                f"ROLE: {req.role}\nLOCATION: {req.location}\n" + "\n".join(f"FACT[{f.key}]: {f.text}" for f in facts) +
                f"\nOUTLOOK: {outlook.label}: {outlook.reason}\n" + "\n".join(f"CANDIDATE_TITLE: {t}" for t in cands))])
        except StructuredOutputError:
            pass
    postings = [JobPosting(**d) for d in state.get("postings", [])]
    warnings = list(dict.fromkeys(state.get("warnings", []) + state.get("errors", [])))
    limitations = list(LIMITATIONS)
    if state.get("fatal_error"):
        limitations.insert(0, "The jobs API was unavailable, so this brief contains NO market evidence.")
    elif stats.n_relevant < deps.settings.min_relevant:
        limitations.insert(0, f"Only {stats.n_relevant} relevant postings were found after {state.get('retry_count', 0)} "
                              f"broadening retries; all findings are directional.")
    notes = RunNotes(
        clarifications=[QA(**c) for c in state.get("clarifications", [])],
        postings_retrieved=state.get("retrieved_total", 0), postings_after_dedup=state.get("deduped_count", 0),
        postings_relevant=stats.n_relevant, postings_analysed=stats.n_analysed,
        broaden_retries_used=state.get("retry_count", 0), assumptions=list(dict.fromkeys(state.get("assumptions", []))),
        warnings=warnings, limitations=limitations, synthetic_data=deps.synthetic,
        data_source="SYNTHETIC test fixtures (not real postings)" if deps.synthetic else "Adzuna Jobs API")
    sources = [SourceRef(posting_id=p.id, title=p.title, company=p.company, url=p.url) for p in postings]
    from .brief import render_markdown
    brief = assemble_brief(request=state["request"], requirements=req, stats=stats, facts=facts, narrative=narrative,
                           run_notes=notes, sources=sources, candidate_titles=cands)
    log_event("brief", insights=len(brief.insights), outlook=brief.hiring_outlook.label)
    return {"brief": brief.model_dump(mode="json"), "brief_markdown": render_markdown(brief)}
