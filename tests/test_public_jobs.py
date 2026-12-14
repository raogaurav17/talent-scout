from datetime import datetime, timezone

import httpx
import pytest

from talent_scout.public_jobs import (PublicJobsAPIError, PublicJobsClient, PublicJobsRateLimitError,
                                      PublicJobsTimeoutError, make_public_jobs_tool)


def himalayas_job(*, guid="h-1", title="Data Analyst", pub_date=None):
    return {
        "guid": guid,
        "title": title,
        "companyName": "Acme",
        "locationRestrictions": ["US"],
        "description": "<p>SQL and Python</p>",
        "applicationLink": f"https://himalayas.app/jobs/{guid}",
        "pubDate": pub_date if pub_date is not None else datetime.now(timezone.utc).timestamp(),
        "minSalary": 9000,
        "maxSalary": 12000,
        "salaryPeriod": "monthly",
        "currency": "USD",
        "employmentType": "Full Time",
    }


def remotive_job(*, job_id=1, title="Data Engineer", location="Worldwide"):
    return {
        "id": job_id,
        "title": title,
        "company_name": "Globex",
        "candidate_required_location": location,
        "description": "<p>SQL and Python</p>",
        "url": f"https://remotive.com/remote-jobs/{job_id}",
        "publication_date": datetime.now(timezone.utc).isoformat(),
        "job_type": "full_time",
    }


def make_client(handler, **kwargs):
    kwargs.setdefault("sleep", lambda _: None)
    return PublicJobsClient(http=httpx.Client(transport=httpx.MockTransport(handler)),
                            backoff_base=0, **kwargs)


def test_search_maps_both_feeds_filters_location_and_keeps_source_attribution():
    def handler(request):
        if request.url.host == "himalayas.app":
            assert request.url.params["q"] == "Data Analyst"
            assert request.url.params["country"] == "US"
            return httpx.Response(200, json={"jobs": [himalayas_job()], "totalCount": 1})
        return httpx.Response(200, json={"jobs": [
            remotive_job(), remotive_job(job_id=2, title="Data Scientist", location="Canada"),
        ]})

    result = make_client(handler).search(what="Data Analyst", where="New York", country="us", max_pages=1)
    assert {p.source_name for p in result.postings} == {"Himalayas", "Remotive"}
    himalayas = next(p for p in result.postings if p.source_name == "Himalayas")
    assert himalayas.id == "himalayas:h-1" and himalayas.company == "Acme"
    assert himalayas.salary_currency == "USD" and himalayas.salary_period == "monthly"
    assert himalayas.salary_min == 9000 and himalayas.url == "https://himalayas.app/jobs/h-1"
    assert all(p.source_name != "Remotive" or p.url.startswith("https://remotive.com/") for p in result.postings)
    assert result.pages_fetched == 1
    assert any("remote roles only" in note for note in result.notes)


def test_himalayas_pagination_and_date_filtering():
    def handler(request):
        if request.url.host == "himalayas.app":
            page = int(request.url.params["page"])
            jobs = [himalayas_job(guid=f"h-{i}") for i in range(20)] if page == 1 else [
                himalayas_job(guid="old", pub_date=0)]
            return httpx.Response(200, json={"jobs": jobs, "totalCount": 21})
        return httpx.Response(200, json={"jobs": []})

    result = make_client(handler).search(what="Data Analyst", where="Remote", country="us",
                                         max_days_old=30, max_pages=2)
    assert result.pages_fetched == 2
    assert result.total_matches == 21
    assert len(result.postings) == 20


def test_remotive_feed_is_cached_for_six_hours():
    counts = {"remotive": 0}

    def handler(request):
        if request.url.host == "himalayas.app":
            return httpx.Response(200, json={"jobs": []})
        counts["remotive"] += 1
        return httpx.Response(200, json={"jobs": [remotive_job()]})

    client = make_client(handler)
    for _ in range(2):
        client.search(what="Data Engineer", where="Remote", country="us", max_pages=1)
    assert counts["remotive"] == 1


def test_one_feed_failure_returns_the_other_feed_with_warning():
    def handler(request):
        if request.url.host == "himalayas.app":
            return httpx.Response(500)
        return httpx.Response(200, json={"jobs": [remotive_job()]})

    result = make_client(handler, max_retries=0).search(
        what="Data Engineer", where="Remote", country="us", max_pages=1)
    assert len(result.postings) == 1 and result.postings[0].source_name == "Remotive"
    assert any("One keyless feed was unavailable" in note for note in result.notes)


def test_both_feed_failures_are_reported():
    client = make_client(lambda _: httpx.Response(503), max_retries=0)
    with pytest.raises(PublicJobsAPIError, match="Himalayas.*Remotive"):
        client.search(what="Data Engineer", where="Remote", country="us", max_pages=1)


def test_source_urls_must_use_the_expected_https_host():
    def handler(request):
        if request.url.host == "himalayas.app":
            job = himalayas_job()
            job["applicationLink"] = "https://example.test/redirect"
            return httpx.Response(200, json={"jobs": [job]})
        job = remotive_job()
        job["url"] = "javascript:alert(1)"
        return httpx.Response(200, json={"jobs": [job]})

    result = make_client(handler).search(what="Data Engineer", where="Remote", country="us", max_pages=1)
    assert result.postings == []
    assert result.skipped_malformed == 2


def test_rate_limit_retry_after_and_timeout_are_bounded():
    sleeps = []
    responses = iter([httpx.Response(429, headers={"Retry-After": "2"}),
                      httpx.Response(200, json={"jobs": []})])
    client = make_client(lambda _: next(responses), max_retries=1, sleep=sleeps.append)
    client._get_json("https://example.test", {})
    assert sleeps == [2.0]

    timed_out = make_client(
        lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=request)),
        max_retries=0,
    )
    with pytest.raises(PublicJobsTimeoutError):
        timed_out._get_json("https://example.test", {})

    limited = make_client(lambda _: httpx.Response(429), max_retries=2)
    with pytest.raises(PublicJobsRateLimitError):
        limited._get_json("https://example.test", {})


def test_tool_schema_and_invocation():
    client = make_client(lambda request: httpx.Response(
        200, json={"jobs": [himalayas_job()], "totalCount": 1}
    ) if request.url.host == "himalayas.app" else httpx.Response(200, json={"jobs": []}))
    tool = make_public_jobs_tool(client)
    assert tool.name == "search_keyless_jobs" and "country" in tool.args
    out = tool.invoke({"what": "Data Analyst", "where": "New York", "country": "us", "max_pages": 1})
    assert out["postings"][0]["id"] == "himalayas:h-1"
