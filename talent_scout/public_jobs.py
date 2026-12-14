"""Keyless public remote-job APIs and their LangChain tool wrapper."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable
from urllib.parse import urlparse

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .logging_setup import log_event, redact
from .schemas import JobPosting, clean_text

HIMALAYAS_SEARCH_URL = "https://himalayas.app/jobs/api/search"
REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
MAX_PAGES = 2
REMOTIVE_CACHE_TTL_S = 6 * 60 * 60
COUNTRY_NAMES = {
    "au": "australia", "br": "brazil", "ca": "canada", "de": "germany", "es": "spain",
    "fr": "france", "gb": "united kingdom", "in": "india", "it": "italy", "jp": "japan",
    "mx": "mexico", "nl": "netherlands", "nz": "new zealand", "sg": "singapore", "us": "united states",
}
COUNTRY_TERMS = {
    "gb": ("united kingdom", "uk", "britain"), "us": ("united states", "usa", "us"),
}


class PublicJobsError(Exception): ...
class PublicJobsRateLimitError(PublicJobsError): ...
class PublicJobsTimeoutError(PublicJobsError): ...
class PublicJobsAPIError(PublicJobsError): ...


@dataclass
class SearchResult:
    postings: list[JobPosting] = field(default_factory=list)
    total_matches: int | None = None
    pages_fetched: int = 0
    skipped_malformed: int = 0
    notes: list[str] = field(default_factory=list)


def _parse_datetime(value) -> datetime | None:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if not isinstance(value, str) or not value:
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result


def _source_url(value, host: str) -> str:
    if not isinstance(value, str):
        raise ValueError("posting missing source URL")
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.hostname not in {host, f"www.{host}"}:
        raise ValueError("posting source URL was not on the expected HTTPS host")
    return value


def _job_text(raw: dict) -> str:
    return f"{raw.get('title', '')} {raw.get('description', '')} {raw.get('excerpt', '')}".lower()


def _matches_query(raw: dict, query: str) -> bool:
    terms = [term for term in re.findall(r"[a-z0-9+#]+", query.lower()) if len(term) > 2]
    return not terms or any(term in _job_text(raw) for term in terms)


def _matches_candidate_location(raw: dict, where: str, country: str) -> bool:
    location = str(raw.get("candidate_required_location") or "").lower()
    if not location or any(word in location for word in ("worldwide", "anywhere", "everywhere", "global")):
        return True
    if not country:
        return True
    if where.strip().lower() in {"remote", "worldwide", "global", "anywhere"}:
        return True
    terms = COUNTRY_TERMS.get(country.lower(), (COUNTRY_NAMES.get(country.lower(), ""),))
    return any(term and term in location for term in terms) or where.lower() in location


def _from_himalayas(raw: dict, country: str) -> JobPosting:
    if not isinstance(raw, dict) or not raw.get("guid") or not raw.get("title"):
        raise ValueError("posting missing guid/title/application link")
    locations = raw.get("locationRestrictions") or []
    location = ", ".join(str(item) for item in locations if item) or "Worldwide"
    return JobPosting(
        id=f"himalayas:{raw['guid']}",
        title=clean_text(raw["title"], 200),
        company=clean_text(raw.get("companyName"), 120) or None,
        location=clean_text(location, 120) or None,
        description=clean_text(raw.get("description") or raw.get("excerpt") or ""),
        url=_source_url(raw.get("applicationLink"), "himalayas.app"),
        created=_parse_datetime(raw.get("pubDate")),
        salary_min=raw.get("minSalary"),
        salary_max=raw.get("maxSalary"),
        salary_currency=clean_text(raw.get("currency"), 3).upper() or None,
        salary_period=clean_text(raw.get("salaryPeriod") or "annual", 20).lower() or None,
        contract_time=clean_text(raw.get("employmentType"), 80) or None,
        country_code=country.lower(),
        source_name="Himalayas",
    )


def _from_remotive(raw: dict, country: str) -> JobPosting:
    if not isinstance(raw, dict) or raw.get("id") is None or not raw.get("title"):
        raise ValueError("posting missing id/title/application link")
    return JobPosting(
        id=f"remotive:{raw['id']}",
        title=clean_text(raw["title"], 200),
        company=clean_text(raw.get("company_name"), 120) or None,
        location=clean_text(raw.get("candidate_required_location"), 120) or "Worldwide",
        description=clean_text(raw.get("description") or ""),
        url=_source_url(raw.get("url"), "remotive.com"),
        created=_parse_datetime(raw.get("publication_date")),
        salary_text=clean_text(raw.get("salary"), 200) or None,
        contract_time=clean_text(raw.get("job_type"), 80) or None,
        country_code=country.lower(),
        source_name="Remotive",
    )


class PublicJobsClient:
    def __init__(self, *, timeout: float = 15.0, max_retries: int = 2,
                 backoff_base: float = 1.0, http: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.max_retries, self.backoff_base, self._sleep, self._clock = max_retries, backoff_base, sleep, clock
        self._http = http or httpx.Client(timeout=timeout)
        self._remotive_cache: tuple[float, list[dict]] | None = None

    def __repr__(self) -> str:
        return "PublicJobsClient(<no credentials>)"

    def _get_json(self, url: str, params: dict) -> dict:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            delay = self.backoff_base * (2 ** attempt)
            try:
                response = self._http.get(url, params=params)
            except httpx.TimeoutException:
                last = PublicJobsTimeoutError("public jobs request timed out")
            except httpx.HTTPError as error:
                last = PublicJobsAPIError(f"network error: {type(error).__name__}")
            else:
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError as error:
                        raise PublicJobsAPIError("public jobs API returned a non-JSON body") from error
                    if not isinstance(data, dict):
                        raise PublicJobsAPIError("public jobs API response was not an object")
                    return data
                if response.status_code == 429:
                    last = PublicJobsRateLimitError(f"public jobs API rate limit reached (HTTP 429)")
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit() and attempt < self.max_retries:
                        delay = min(float(retry_after), 30.0)
                    else:
                        raise last
                elif response.status_code >= 500:
                    last = PublicJobsAPIError(f"public jobs API server error (HTTP {response.status_code})")
                else:
                    raise PublicJobsAPIError(f"public jobs API rejected the request (HTTP {response.status_code})")
            if attempt < self.max_retries:
                log_event("public_jobs_retry", reason=redact(str(last)), attempt=attempt, delay=delay)
                self._sleep(delay)
        assert last is not None
        raise last

    def _remotive_jobs(self) -> list[dict]:
        now = self._clock()
        if self._remotive_cache and now - self._remotive_cache[0] < REMOTIVE_CACHE_TTL_S:
            return self._remotive_cache[1]
        data = self._get_json(REMOTIVE_URL, {})
        jobs = data.get("jobs")
        if not isinstance(jobs, list):
            raise PublicJobsAPIError("Remotive response failed validation (missing 'jobs' list)")
        self._remotive_cache = (now, jobs)
        return jobs

    def search(self, *, what: str, where: str, country: str, max_days_old: int = 30,
               max_pages: int = 2) -> SearchResult:
        if not (1 <= max_days_old <= 365 and 1 <= max_pages <= MAX_PAGES):
            raise PublicJobsAPIError("invalid public jobs search limits")
        result = SearchResult()
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_days_old)
        failures = []

        try:
            for page in range(1, max_pages + 1):
                params = {"q": what, "sort": "recent", "page": page}
                if re.fullmatch(r"[a-z]{2}", country.lower()):
                    params["country"] = country.upper()
                data = self._get_json(HIMALAYAS_SEARCH_URL, params)
                jobs = data.get("jobs")
                if not isinstance(jobs, list):
                    raise PublicJobsAPIError("Himalayas response failed validation (missing 'jobs' list)")
                result.pages_fetched += 1
                total = data.get("totalCount")
                if isinstance(total, int):
                    result.total_matches = max(result.total_matches or 0, total)
                for raw in jobs:
                    try:
                        posting = _from_himalayas(raw, country)
                    except (TypeError, ValueError):
                        result.skipped_malformed += 1
                        continue
                    if posting.created and posting.created < cutoff:
                        continue
                    result.postings.append(posting)
                if len(jobs) < 20:
                    break
        except PublicJobsError as error:
            failures.append(f"Himalayas: {error}")

        try:
            for raw in self._remotive_jobs():
                if not _matches_query(raw, what) or not _matches_candidate_location(raw, where, country):
                    continue
                try:
                    posting = _from_remotive(raw, country)
                except (TypeError, ValueError):
                    result.skipped_malformed += 1
                    continue
                if posting.created and posting.created < cutoff:
                    continue
                result.postings.append(posting)
        except PublicJobsError as error:
            failures.append(f"Remotive: {error}")

        if len(failures) == 2:
            raise PublicJobsAPIError("; ".join(failures))
        if failures:
            result.notes.append("One keyless feed was unavailable; results may be incomplete. " + failures[0])
        result.notes.append(
            "Both feeds cover remote roles only; location matches mean candidate eligibility, not local office demand."
        )
        return result


class PublicJobsSearchArgs(BaseModel):
    what: str = Field(description="Job title or keywords")
    where: str = Field(description="Location, e.g. 'Toronto', 'Germany', or 'Remote'")
    country: str = Field(description="ISO country code when known, e.g. 'ca' or 'de'")
    max_days_old: int = Field(30, ge=1, le=365, description="Only postings published within N days")
    max_pages: int = Field(2, ge=1, le=MAX_PAGES, description="Himalayas pages to fetch (up to 20 results each)")


def make_public_jobs_tool(client: PublicJobsClient):
    """Build the LangChain tool around an injected client (real or fake)."""

    @tool("search_keyless_jobs", args_schema=PublicJobsSearchArgs)
    def search_keyless_jobs(what: str, where: str, country: str, max_days_old: int = 30,
                            max_pages: int = 2) -> dict:
        """Search keyless Himalayas and Remotive remote-job feeds."""
        result = client.search(what=what, where=where, country=country, max_days_old=max_days_old,
                               max_pages=max_pages)
        return {"total_matches": result.total_matches, "pages_fetched": result.pages_fetched,
                "skipped_malformed": result.skipped_malformed, "notes": result.notes,
                "postings": [posting.model_dump(mode="json") for posting in result.postings]}

    return search_keyless_jobs
