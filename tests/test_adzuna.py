import httpx
import pytest

from talent_scout.adzuna import (AdzunaAPIError, AdzunaAuthError, AdzunaClient, AdzunaRateLimitError,
                                 AdzunaTimeoutError, make_adzuna_tool)


def raw(i):
    return {"id": str(i), "title": f"Data Analyst {i}", "company": {"display_name": "Acme"},
            "location": {"display_name": "Bangalore"}, "description": "<b>SQL</b> needed", "created": "2026-12-01T00:00:00Z",
            "redirect_url": "https://x/y"}


def client(handler, **kw):
    sleeps = []
    c = AdzunaClient("id", "key", http=httpx.Client(transport=httpx.MockTransport(handler)), backoff_base=1.0,
                     sleep=sleeps.append, **kw)
    return c, sleeps


SEARCH = dict(what="data analyst", where="Bangalore", country="in", max_pages=3, results_per_page=2)


def test_pagination_stops_on_short_page_and_sanitises():
    pages = {"1": [raw(1), raw(2)], "2": [raw(3)]}
    c, _ = client(lambda r: httpx.Response(200, json={"count": 3, "results": pages[r.url.path.rsplit("/", 1)[1]]}))
    res = c.search(**SEARCH)
    assert [p.id for p in res.postings] == ["1", "2", "3"] and res.pages_fetched == 2 and res.total_matches == 3
    assert "<b>" not in res.postings[0].description


def test_empty_response():
    c, _ = client(lambda r: httpx.Response(200, json={"count": 0, "results": []}))
    assert c.search(**SEARCH).postings == []


def test_429_retries_with_exponential_backoff_then_raises():
    n = {"c": 0}

    def h(r):
        n["c"] += 1
        return httpx.Response(429)
    c, sleeps = client(h, max_retries=3)
    with pytest.raises(AdzunaRateLimitError):
        c.search(**SEARCH)
    assert n["c"] == 4 and sleeps == [1.0, 2.0, 4.0]


def test_429_then_success_honours_retry_after():
    seq = iter([httpx.Response(429, headers={"Retry-After": "3"}), httpx.Response(200, json={"results": [raw(1)]})])
    c, sleeps = client(lambda r: next(seq))
    assert len(c.search(**SEARCH).postings) == 1 and sleeps == [3.0]


def test_auth_failure_is_not_retried():
    n = {"c": 0}

    def h(r):
        n["c"] += 1
        return httpx.Response(401)
    c, sleeps = client(h)
    with pytest.raises(AdzunaAuthError):
        c.search(**SEARCH)
    assert n["c"] == 1 and sleeps == []


def test_missing_credentials_fail_fast():
    c = AdzunaClient("", "", http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    with pytest.raises(AdzunaAuthError):
        c.search(**SEARCH)


def test_timeout_bounded_retries():
    def h(r):
        raise httpx.ReadTimeout("slow", request=r)
    c, sleeps = client(h, max_retries=2)
    with pytest.raises(AdzunaTimeoutError):
        c.search(**SEARCH)
    assert len(sleeps) == 2


def test_malformed_payloads():
    c, _ = client(lambda r: httpx.Response(200, json={"results": "nope"}))
    with pytest.raises(AdzunaAPIError):
        c.search(**SEARCH)
    c, _ = client(lambda r: httpx.Response(200, text="<html>"))
    with pytest.raises(AdzunaAPIError):
        c.search(**SEARCH)


def test_malformed_items_skipped_and_partial_page_failure_keeps_data():
    seq = iter([httpx.Response(200, json={"results": [raw(1), {"id": None}]}), httpx.Response(500)] * 1)
    c, _ = client(lambda r: next(seq, httpx.Response(500)), max_retries=0)
    res = c.search(**{**SEARCH, "results_per_page": 2})
    assert len(res.postings) == 1 and res.skipped_malformed == 1 and res.notes


def test_unsupported_country_and_secret_not_in_repr():
    c, _ = client(lambda r: httpx.Response(200, json={"results": []}))
    with pytest.raises(AdzunaAPIError):
        c.search(**{**SEARCH, "country": "zz"})
    assert "key" not in repr(c)


def test_tool_schema_and_invocation():
    c, _ = client(lambda r: httpx.Response(200, json={"count": 1, "results": [raw(1)]}))
    tool = make_adzuna_tool(c)
    assert tool.name == "search_adzuna_jobs" and "country" in tool.args
    out = tool.invoke({"what": "data analyst", "where": "Bangalore", "country": "in", "max_pages": 1})
    assert out["total_matches"] == 1 and out["postings"][0]["id"] == "1"
    with pytest.raises(Exception):
        tool.invoke({"what": "x", "where": "y", "country": "in", "max_pages": 99})
