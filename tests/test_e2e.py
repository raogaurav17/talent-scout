from talent_scout.testing.fakes import RuleBasedLLM, SyntheticJobsClient
from talent_scout.schemas import MarketBrief


def test_clear_request_skips_clarification(make_runner):
    runner, _ = make_runner()
    st = runner.start("Data Analyst, Bangalore")
    assert st.done and st.interrupt is None
    brief = MarketBrief(**st.values["brief"])
    assert not brief.run_notes.clarifications
    assert brief.hiring_outlook.label in {"Favourable", "Competitive", "Hard to fill"}
    assert brief.run_notes.synthetic_data
    assert all(i.confidence in {"High", "Medium", "Low"} for i in brief.insights)


def test_ambiguous_request_pauses_and_resumes_same_thread(make_runner):
    runner, _ = make_runner(kind="swe")
    st = runner.start("Engineer, Texas")
    assert not st.done and st.interrupt["type"] == "clarification"
    assert 1 <= len(st.interrupt["questions"]) <= 3
    tid = st.thread_id
    answers = {q: a for q, a in zip(st.interrupt["questions"], ["Software Engineer", "Houston"])}
    st2 = runner.resume(tid, answers)
    assert st2.thread_id == tid and st2.done
    brief = MarketBrief(**st2.values["brief"])
    assert brief.requirements.role == "Software Engineer" and brief.requirements.location == "Houston"
    assert len(brief.run_notes.clarifications) == len(answers)


def test_vague_answers_do_not_loop_forever(make_runner):
    runner, _ = make_runner(kind="swe")
    st = runner.start("Engineer, Texas")
    st2 = runner.resume(st.thread_id, ["idk", "whatever"])
    assert st2.done and st2.interrupt is None
    brief = MarketBrief(**st2.values["brief"])
    assert any("Proceeded without full clarification" in a for a in brief.run_notes.assumptions)


def test_partially_vague_answer_asks_again_but_is_bounded(make_runner):
    runner, _ = make_runner(kind="swe")
    st = runner.start("Engineer, Texas")
    st = runner.resume(st.thread_id, ["software engineer", "any"])   # location still ambiguous
    assert st.interrupt is not None and st.interrupt["round"] == 2
    st = runner.resume(st.thread_id, ["", "n/a"])
    assert st.done                                                    # max rounds reached: proceeds


def test_retry_limit_and_disclosure(make_runner):
    client = SyntheticJobsClient(total=4, inject=False)
    runner, _ = make_runner(client=client)
    st = runner.start("Data Analyst, Bangalore")
    assert st.done
    assert st.values["retry_count"] == 2                              # broadened exactly twice, then stopped
    assert len(client.calls) <= 3 * 5                                 # bounded fetch rounds
    brief = MarketBrief(**st.values["brief"])
    assert any("retries exhausted" in w.lower() for w in brief.run_notes.warnings)
    assert any("directional" in l for l in brief.run_notes.limitations)
    assert "Broadening 2/2" in " ".join(brief.run_notes.assumptions)


def test_original_intent_preserved_when_broadening(make_runner):
    client = SyntheticJobsClient(total=4, inject=False)
    runner, _ = make_runner(client=client)
    st = runner.start("Data Analyst, Bangalore")
    plan = st.values["search_plan"]
    assert plan["location"] == "Bangalore" and "Data Analyst" in plan["title_variants"]
    assert st.values["requirements"]["role"] == "Data Analyst"


def test_more_than_200_postings_are_batched_and_not_double_counted(make_runner):
    runner, deps = make_runner(total=500, batch_size=40)
    st = runner.start("Data Analyst, Bangalore")
    results = st.values["batch_results"]
    assert len(results) > 1 or len(st.values["postings"]) <= 40
    ids = [it["posting_id"] for r in results for it in r["items"]]
    assert len(ids) == len(set(ids))
    stats = st.values["stats"]
    assert stats["n_analysed"] == len(ids) <= stats["n_relevant"]
    assert max(s["postings"] for s in stats["skills"]) <= stats["n_analysed"]


def test_partial_batch_failure_degrades_gracefully(make_runner):
    calls = {"n": 0}
    base = RuleBasedLLM()

    def flaky(messages):
        text = "\n".join(str(m.content) for m in messages)
        if 'id="syn-0"' in text:
            calls["n"] += 1
        if 'id="syn-0"' in text and calls["n"] <= 2:
            raise ValueError("malformed json")
        return base._h_BatchExtraction(text)

    llm = RuleBasedLLM(overrides={__import__("talent_scout.schemas", fromlist=["x"]).BatchExtraction: flaky})
    runner, _ = make_runner(total=200, llm=llm, batch_size=30)
    st = runner.start("Data Analyst, Bangalore")
    assert st.done
    assert any(r["status"] == "fallback" for r in st.values["batch_results"])
    brief = MarketBrief(**st.values["brief"])
    assert brief.run_notes.postings_analysed == brief.run_notes.postings_relevant
    assert any("deterministic skill dictionary" in w for w in brief.run_notes.warnings)


def test_feed_failure_produces_degraded_brief_not_crash(make_runner):
    from talent_scout.public_jobs import PublicJobsAPIError
    client = SyntheticJobsClient(fail=PublicJobsAPIError("feeds unavailable"))
    runner, _ = make_runner(client=client)
    st = runner.start("Data Analyst, Bangalore")
    assert st.done
    brief = MarketBrief(**st.values["brief"])
    assert brief.run_notes.postings_relevant == 0
    assert any("NO market evidence" in l for l in brief.run_notes.limitations)


def test_prompt_injection_is_flagged_not_obeyed(make_runner):
    runner, _ = make_runner()
    st = runner.start("Data Analyst, Bangalore")
    brief = MarketBrief(**st.values["brief"])
    assert any("instruction-like text" in w for w in brief.run_notes.warnings)
    assert "10 million" not in brief.summary and "10000000" not in brief.model_dump_json()


def test_unique_thread_ids_isolate_runs(make_runner):
    runner, _ = make_runner(kind="swe")
    a, b = runner.start("Engineer, Texas"), runner.start("Engineer, Texas")
    assert a.thread_id != b.thread_id
    runner.resume(a.thread_id, ["Software Engineer", "Houston"])
    assert runner.status(b.thread_id).interrupt is not None            # b is still paused


def test_empty_request_rejected(make_runner):
    import pytest
    runner, _ = make_runner()
    with pytest.raises(ValueError):
        runner.start("   ")


def test_plan_approval_second_interrupt(make_runner):
    runner, _ = make_runner(require_plan_approval=True)
    st = runner.start("Data Analyst, Bangalore")
    assert st.interrupt["type"] == "plan_approval"
    st = runner.resume(st.thread_id, {"plan": {"max_days_old": 14}})
    assert st.done and st.values["search_plan"]["max_days_old"] == 14
