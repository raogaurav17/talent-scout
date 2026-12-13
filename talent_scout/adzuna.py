"""Adzuna client (HTTP, pagination, retries) and the LangChain @tool wrapper.

Network/business logic lives here, separate from graph orchestration. The HTTP client and sleep
function are injectable so tests never touch the network or actually sleep.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .logging_setup import log_event, redact
from .schemas import JobPosting

SUPPORTED_COUNTRIES = ["at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in", "it", "mx", "nl", "nz",
                       "pl", "sg", "us", "za"]
BASE_URL = "https://api.adzuna.com/v1/api/jobs"


class AdzunaError(Exception): ...
class AdzunaAuthError(AdzunaError): ...
class AdzunaRateLimitError(AdzunaError): ...
class AdzunaTimeoutError(AdzunaError): ...
class AdzunaAPIError(AdzunaError): ...


@dataclass
class SearchResult:
    postings: list[JobPosting] = field(default_factory=list)
    total_matches: int | None = None
    pages_fetched: int = 0
    skipped_malformed: int = 0
    notes: list[str] = field(default_factory=list)


class AdzunaClient:
    def __init__(self, app_id: str, app_key: str, *, timeout: float = 15.0, max_retries: int = 3,
                 backoff_base: float = 1.0, http: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self._id, self._key = app_id, app_key
        self.max_retries, self.backoff_base, self._sleep = max_retries, backoff_base, sleep
        self._http = http or httpx.Client(timeout=timeout)

    def __repr__(self) -> str:  # never leak credentials
        return "AdzunaClient(<redacted>)"

    def _get(self, country: str, page: int, params: dict) -> dict:
        if not (self._id and self._key):
            raise AdzunaAuthError("Adzuna credentials are missing (set ADZUNA_APP_ID / ADZUNA_APP_KEY)")
        url = f"{BASE_URL}/{country}/search/{page}"
        q = {"app_id": self._id, "app_key": self._key, "content-type": "application/json", **params}
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self._http.get(url, params=q)
            except httpx.TimeoutException as e:
                last = AdzunaTimeoutError("Adzuna request timed out")
            except httpx.HTTPError as e:
                last = AdzunaAPIError(f"network error: {type(e).__name__}")
            else:
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        raise AdzunaAPIError("Adzuna returned non-JSON body")
                    if not isinstance(data, dict) or not isinstance(data.get("results", []), list):
                        raise AdzunaAPIError("Adzuna response failed validation (missing 'results' list)")
                    return data
                if r.status_code in (401, 403):
                    raise AdzunaAuthError(f"Adzuna rejected credentials (HTTP {r.status_code})")
                if r.status_code == 429:
                    last = AdzunaRateLimitError("Adzuna rate limit (HTTP 429)")
                    ra = r.headers.get("Retry-After")
                    if ra and ra.isdigit() and attempt < self.max_retries:
                        self._sleep(min(float(ra), 30.0))
                        log_event("adzuna_retry", reason="429", attempt=attempt, retry_after=ra)
                        continue
                elif r.status_code >= 500:
                    last = AdzunaAPIError(f"Adzuna server error (HTTP {r.status_code})")
                else:
                    raise AdzunaAPIError(f"Adzuna request rejected (HTTP {r.status_code})")
            if attempt < self.max_retries:
                delay = self.backoff_base * (2 ** attempt)
                log_event("adzuna_retry", reason=redact(str(last)), attempt=attempt, delay=delay)
                self._sleep(delay)
        assert last is not None
        raise last

    def search(self, *, what: str, where: str, country: str, max_days_old: int = 30, max_pages: int = 2,
               results_per_page: int = 50, distance_km: int | None = None) -> SearchResult:
        country = country.lower()
        if country not in SUPPORTED_COUNTRIES:
            raise AdzunaAPIError(f"unsupported country '{country}'")
        res = SearchResult()
        params = {"what": what, "where": where, "results_per_page": results_per_page,
                  "max_days_old": max_days_old, "sort_by": "date"}
        if distance_km:
            params["distance"] = distance_km
        for page in range(1, max_pages + 1):
            try:
                data = self._get(country, page, params)
            except AdzunaAuthError:
                raise
            except AdzunaError as e:
                if page == 1:
                    raise
                res.notes.append(f"page {page} failed ({type(e).__name__}); kept {len(res.postings)} postings")
                break
            res.pages_fetched += 1
            if isinstance(data.get("count"), int):
                res.total_matches = data["count"]
            items = data.get("results", [])
            for raw in items:
                try:
                    res.postings.append(JobPosting.from_adzuna(raw, country))
                except Exception:
                    res.skipped_malformed += 1
            if len(items) < results_per_page:
                break
        return res


class AdzunaSearchArgs(BaseModel):
    what: str = Field(description="Job title or keywords to search, e.g. 'data analyst'")
    where: str = Field(description="Location text, e.g. 'Bangalore' or 'Texas'")
    country: str = Field(description=f"Adzuna country code, one of {SUPPORTED_COUNTRIES}")
    max_days_old: int = Field(30, ge=1, le=365, description="Only postings newer than N days")
    max_pages: int = Field(2, ge=1, le=8, description="Pages of up to 50 results to fetch")
    distance_km: int | None = Field(None, ge=1, le=300, description="Optional search radius")


def make_adzuna_tool(client):
    """Build the LangChain tool around an injected client (real or fake)."""

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchArgs)
    def search_adzuna_jobs(what: str, where: str, country: str, max_days_old: int = 30, max_pages: int = 2,
                           distance_km: int | None = None) -> dict:
        """Search live job postings on Adzuna for one title/keyword query in one location.
        Returns total_matches (Adzuna's unfiltered count) and the postings found."""
        r = client.search(what=what, where=where, country=country, max_days_old=max_days_old,
                          max_pages=max_pages, distance_km=distance_km)
        return {"total_matches": r.total_matches, "pages_fetched": r.pages_fetched,
                "skipped_malformed": r.skipped_malformed, "notes": r.notes,
                "postings": [p.model_dump(mode="json") for p in r.postings]}

    return search_adzuna_jobs
