"""REAL-API integration tests. Opt in with SCOUT_RUN_REAL_API_TESTS=1."""
import os

import pytest

needs_jobs_api = pytest.mark.skipif(not os.getenv("SCOUT_RUN_REAL_API_TESTS"),
                                    reason="set SCOUT_RUN_REAL_API_TESTS=1 to call public job APIs")
needs_llm = pytest.mark.skipif(not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
                                    or os.getenv("NVIDIA_API_KEY")),
                               reason="real LLM key not set")


@needs_jobs_api
def test_real_public_jobs_fetch():
    from talent_scout.public_jobs import PublicJobsClient
    c = PublicJobsClient()
    r = c.search(what="data analyst", where="New York", country="us", max_pages=1)
    assert r.postings


@needs_jobs_api
@needs_llm
def test_real_end_to_end_clear_request():
    from talent_scout.llm import build_default_deps
    from talent_scout.runner import ScoutRunner
    st = ScoutRunner(build_default_deps()).start("Data Analyst, Bangalore")
    assert st.done and st.values["brief"]["hiring_outlook"]["label"]
