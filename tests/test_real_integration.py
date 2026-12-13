"""REAL-API integration tests. Skipped unless ADZUNA_APP_ID/KEY (and an LLM key) are set. These are NOT mocked."""
import os

import pytest

needs_adzuna = pytest.mark.skipif(not (os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY")),
                                  reason="real Adzuna credentials not set")
needs_llm = pytest.mark.skipif(not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")),
                               reason="real LLM key not set")


@needs_adzuna
def test_real_adzuna_fetch():
    from talent_scout.adzuna import AdzunaClient
    c = AdzunaClient(os.environ["ADZUNA_APP_ID"], os.environ["ADZUNA_APP_KEY"])
    r = c.search(what="data analyst", where="Bangalore", country="in", max_pages=1)
    assert r.pages_fetched == 1 and r.postings


@needs_adzuna
@needs_llm
def test_real_end_to_end_clear_request():
    from talent_scout.llm import build_default_deps
    from talent_scout.runner import ScoutRunner
    st = ScoutRunner(build_default_deps()).start("Data Analyst, Bangalore")
    assert st.done and st.values["brief"]["hiring_outlook"]["label"]
