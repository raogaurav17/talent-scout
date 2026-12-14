import pytest
from pydantic import ValidationError

from talent_scout import nodes as N
from talent_scout.brief import (Fact, compute_outlook, confidence_for, numbers_grounded, assemble_brief, build_facts,
                                render_markdown)
from talent_scout.config import Settings
from talent_scout.llm import Deps, StructuredOutputError, invoke_structured
from talent_scout.schemas import (BriefNarrative, ClarityAssessment, HiringRequirements, InsightText, MarketStats,
                                  RunNotes, SalaryStats, SearchPlan, MarketBrief, RecencyStats, SkillStat, SourceRef)
from talent_scout.testing.fakes import RuleBasedLLM


def test_confidence_thresholds():
    assert [confidence_for(n) for n in (0, 9, 10, 29, 30, 500)] == ["Low", "Low", "Medium", "Medium", "High", "High"]
    assert confidence_for(40, downgrade=True) == "Medium" and confidence_for(3, downgrade=True) == "Low"


def test_number_guard_rejects_invented_statistics():
    facts = [Fact(key="a", text="Median is INR 3,340,000 across 28 postings.", supporting_postings=28, confidence="Medium")]
    assert numbers_grounded("The median is INR 3340000 from 28 postings.", facts)
    assert not numbers_grounded("Median salary is 4,100,000.", facts)
    assert numbers_grounded("Top 3 skills", facts)


def test_keyless_feed_brief_discloses_limited_structured_salary_data():
    facts = build_facts(MarketStats(n_relevant=5, salary=SalaryStats(n_missing=5)))
    assert "limited structured salary data" in next(f.text for f in facts if f.key == "salary")
    assert not any(f.key == "pay_transparency" for f in facts)


def _stats(n=40, employers=20, within30=40, skills=3):
    return MarketStats(n_relevant=n, n_analysed=n, unique_employers=employers,
                       recency=RecencyStats(within_7d=10, within_30d=within30, older=n - within30),
                       salary=SalaryStats(currency="USD", n_used=20, p25=80000, median=95000, p75=110000, n_explicit=20,
                                          disclosure_pct=50, spread_ratio=1.4),
                       skills=[SkillStat(skill=f"S{i}", postings=n, pct_of_analysed=100, posting_ids=["1"]) for i in range(skills)],
                       title_counts=[("Data Analyst", n)])


def test_outlook_heuristic_is_deterministic_and_labelled():
    assert compute_outlook(_stats()).label == "Hard to fill"
    assert compute_outlook(_stats(employers=5, within30=5, skills=0)).label == "Favourable"
    low = compute_outlook(_stats(n=4))
    assert low.label == "Competitive" and "low-confidence" in low.reason
    assert "NOT measure" in low.method


def test_llm_summary_with_invented_numbers_falls_back_to_template():
    stats = _stats()
    facts = build_facts(stats)
    narr = BriefNarrative(summary="Median pay is USD 999,999 for 12345 roles.", recommended_title="Made Up Title",
                          insight_texts=[InsightText(fact_key="salary", text="Pay is USD 123,456.")])
    notes = RunNotes()
    b = assemble_brief(request="r", requirements=HiringRequirements(role="Data Analyst", location="X"), stats=stats,
                       facts=facts, narrative=narr, run_notes=notes,
                       sources=[SourceRef(posting_id="1", title="Data Analyst", company="Acme",
                                          url="https://himalayas.app/jobs/1", source_name="Himalayas")],
                       candidate_titles=["Data Analyst"])
    assert "999" not in b.summary and b.recommendations.job_title == "Data Analyst"
    assert "123,456" not in next(i.text for i in b.insights if i.fact_key == "salary")
    assert any("rejected" in w for w in notes.warnings)
    assert "via [Himalayas]" in render_markdown(b) and "https://himalayas.app/jobs/1" in render_markdown(b)
    MarketBrief.model_validate(b.model_dump())                      # schema round-trips


def test_structured_output_validation_errors():
    with pytest.raises(ValidationError):
        SearchPlan(title_variants=[], location="x", country_code="us")
    with pytest.raises(ValidationError):
        SearchPlan(title_variants=["a"], location="x", country_code="us", target_postings=5000)
    assert len(ClarityAssessment(is_clear=False, questions=list("abcdef")).questions) == 3


def test_invoke_structured_retries_then_uses_fallback_then_raises():
    good = RuleBasedLLM()
    n = {"c": 0}

    def bad(_):
        n["c"] += 1
        return {"is_clear": "not-a-bool-or-valid"}
    broken = RuleBasedLLM(overrides={ClarityAssessment: bad})
    out = invoke_structured([broken, good], ClarityAssessment, [__import__("langchain_core.messages", fromlist=["x"]).HumanMessage("Extracted: {\"role\":\"Data Analyst\",\"location\":\"Pune\"}\n")])
    assert out.is_clear and n["c"] == 2                               # 1 try + 1 retry on primary, then fallback
    with pytest.raises(StructuredOutputError):
        invoke_structured([broken], ClarityAssessment, [])


def _deps(**s):
    return Deps(llm=RuleBasedLLM(), jobs=None, settings=Settings(**s))


def test_clarity_routing_decisions():
    assert N.route_clarity({"clarity": {"is_clear": True}}) == "search_planner"
    assert N.route_clarity({"clarity": {"is_clear": False, "proceed": False}}) == "clarify"
    assert N.route_clarity({"clarity": {"is_clear": False, "proceed": True}}) == "search_planner"


def test_assess_clarity_flags_ambiguity_and_caps_rounds():
    st = {"request": "Engineer, Texas", "requirements": HiringRequirements(role="Engineer", location="Texas").model_dump(),
          "clarifications": [], "clarification_rounds": 0}
    out = N.assess_clarity(st, _deps())
    assert not out["clarity"]["is_clear"] and not out["clarity"]["proceed"] and len(out["clarity"]["questions"]) == 2
    out = N.assess_clarity({**st, "clarification_rounds": 2}, _deps())
    assert out["clarity"]["proceed"] and out["assumptions"]
    clear = N.assess_clarity({**st, "requirements": HiringRequirements(role="Data Analyst", location="Pune").model_dump()}, _deps())
    assert clear["clarity"]["is_clear"]


def test_missing_fields_force_a_question_even_if_llm_says_clear():
    llm = RuleBasedLLM(overrides={ClarityAssessment: lambda m: ClarityAssessment(is_clear=True)})
    st = {"request": "hiring", "requirements": HiringRequirements().model_dump(), "clarifications": []}
    out = N.assess_clarity(st, Deps(llm=llm, jobs=None, settings=Settings()))
    assert not out["clarity"]["is_clear"] and len(out["clarity"]["questions"]) == 2


def test_clarification_fallback_uses_answers_without_a_working_llm():
    req = HiringRequirements(role="Data Enginner delhi")
    merged = N._fallback_refine_requirements(
        req, ["Which city, state or country should I search in?"], ["delhi"], "Data Enginner delhi")
    assert merged.role == "Data Enginner"
    assert merged.location == "delhi" and merged.country_code == "in"


def test_fetch_skips_when_location_is_still_missing():
    plan = SearchPlan(title_variants=["Data Engineer"], location="", country_code="in").model_dump()
    deps = Deps(llm=RuleBasedLLM(), jobs=None, settings=Settings())
    result = N.fetch_postings({"search_plan": plan, "raw_postings": []}, deps)
    assert result["fatal_error"] and "no location" in result["fatal_error"].lower()


def test_evidence_routing_respects_retry_cap():
    d = _deps(min_relevant=10, max_broaden_retries=2)
    base = {"evidence_sufficient": False, "postings": [], "requirements": {"role": "x"}}
    assert N.route_after_evidence({**base, "retry_count": 0}, d) == "broaden_search"
    assert N.route_after_evidence({**base, "retry_count": 1}, d) == "broaden_search"
    assert N.route_after_evidence({**base, "retry_count": 2}, d) == "aggregate_results"       # cap reached, no data
    posts = [{"id": str(i)} for i in range(95)]
    sends = N.route_after_evidence({**base, "retry_count": 2, "postings": posts}, d)
    assert [len(s.arg["postings"]) for s in sends] == [40, 40, 15]                              # batched, nothing lost
    assert N.route_after_evidence({**base, "fatal_error": "x"}, d) == "generate_brief"


def test_vague_answer_detection_and_answer_normalisation():
    assert all(N.is_vague(x) for x in ["idk", "Not sure.", "ANY", "", " ? ", "whatever"])
    assert not N.is_vague("Software Engineer")
    qs = ["q1", "q2"]
    assert N._normalize_answers(qs, {"q2": "b", "q1": "a"}) == ["a", "b"]
    assert N._normalize_answers(qs, ["a"]) == ["a", ""]
    assert N._normalize_answers(qs, "only") == ["only", ""]
