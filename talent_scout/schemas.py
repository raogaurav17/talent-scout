"""Pydantic schemas: LLM outputs, domain objects and the final brief.

Rule of thumb: the LLM may only produce text/labels/ids (schemas ending in
Result/Extraction/Narrative/Assessment/Plan). Every number in the final brief is
computed by deterministic code in analysis.py / brief.py.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
WorkArrangement = Literal["remote", "hybrid", "on-site", "any"]

MAX_DESC_CHARS = 2000
_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
INJECTION_RE = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|prompts)|disregard (the )?(above|previous)|"
    r"you are now|system prompt|new instructions:|</?\s*(system|assistant)\s*>)", re.I)


def clean_text(text: str | None, limit: int = MAX_DESC_CHARS) -> str:
    """Strip HTML/control chars and truncate. External text is untrusted data."""
    t = _TAG_RE.sub(" ", text or "")
    t = _CTRL_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()[:limit]


# ---------------------------------------------------------------- LLM-facing schemas
class HiringRequirements(BaseModel):
    role: str = Field("", description="Job title/role as the user stated it; empty if missing")
    location: str = Field("", description="City, state or country as stated; empty if missing")
    country_code: str = Field("", description="Adzuna country code (in, us, gb, au, ca, de, fr, ...) or empty if unknown")
    seniority: str | None = Field(None, description="junior/mid/senior/lead etc. if stated")
    work_arrangement: WorkArrangement = "any"
    currency: str | None = Field(None, description="ISO 4217 currency code if the user asked for one")
    notes: str | None = None

    @field_validator("country_code")
    @classmethod
    def _cc(cls, v: str) -> str:
        return (v or "").strip().lower()

    @field_validator("currency")
    @classmethod
    def _cur(cls, v: str | None) -> str | None:
        return v.strip().upper() if v and v.strip() else None


class ClarityAssessment(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search")
    ambiguities: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions if not clear")
    default_assumptions: list[str] = Field(
        default_factory=list, description="Assumptions to use if the user cannot or will not clarify")

    @field_validator("questions")
    @classmethod
    def _max3(cls, v: list[str]) -> list[str]:
        return [q.strip() for q in v if q and q.strip()][:3]


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=6)
    location: str
    country_code: str
    max_days_old: int = Field(30, ge=1, le=365, description="Only postings newer than this many days")
    target_postings: int = Field(100, ge=10, le=400)
    distance_km: int | None = Field(None, ge=1, le=300)

    @field_validator("title_variants")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for t in v:
            k = t.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(t.strip())
        if not out:
            raise ValueError("title_variants empty")
        return out


class TitleSuggestions(BaseModel):
    titles: list[str] = Field(default_factory=list, max_length=4)


class RelevanceResult(BaseModel):
    relevant_ids: list[str] = Field(default_factory=list)


class PostingExtraction(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list, max_length=25)


class BatchExtraction(BaseModel):
    items: list[PostingExtraction] = Field(default_factory=list)


class InsightText(BaseModel):
    fact_key: str
    text: str


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences; use ONLY numbers present in the FACTS")
    recommended_title: str = Field(description="Must be one of the CANDIDATE_TITLEs")
    insight_texts: list[InsightText] = Field(default_factory=list)


# ---------------------------------------------------------------- domain objects
class JobPosting(BaseModel):
    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    url: str | None = None
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    country_code: str = ""
    injection_flag: bool = False

    @classmethod
    def from_adzuna(cls, raw: dict, country: str) -> "JobPosting":
        if not isinstance(raw, dict) or not raw.get("id") or not raw.get("title"):
            raise ValueError("posting missing id/title")
        created = None
        if raw.get("created"):
            try:
                created = datetime.fromisoformat(str(raw["created"]).replace("Z", "+00:00"))
            except ValueError:
                created = None

        def num(x):
            try:
                v = float(x)
                return v if v == v else None
            except (TypeError, ValueError):
                return None

        desc = raw.get("description") or ""
        return cls(
            id=str(raw["id"]), title=clean_text(raw["title"], 200),
            company=clean_text((raw.get("company") or {}).get("display_name"), 120) or None,
            location=clean_text((raw.get("location") or {}).get("display_name"), 120) or None,
            description=clean_text(desc), url=raw.get("redirect_url"), created=created,
            salary_min=num(raw.get("salary_min")), salary_max=num(raw.get("salary_max")),
            salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
            contract_time=raw.get("contract_time"), country_code=country.lower(),
            injection_flag=bool(INJECTION_RE.search(f"{raw.get('title','')} {desc}")),
        )


# ---------------------------------------------------------------- statistics (all computed in code)
class SalaryStats(BaseModel):
    currency: str | None = None
    period: str = "year"
    n_used: int = 0
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    n_explicit: int = 0            # explicit, valid, any currency
    n_estimated: int = 0           # Adzuna-predicted, excluded from stats
    n_missing: int = 0
    n_inconsistent: int = 0
    n_other_currency: int = 0
    n_hourly_converted: int = 0
    disclosure_pct: float = 0.0    # explicit / relevant postings
    spread_ratio: float | None = None


class EmployerStat(BaseModel):
    name: str
    postings: int


class SkillStat(BaseModel):
    skill: str
    postings: int
    pct_of_analysed: float
    posting_ids: list[str]


class RecencyStats(BaseModel):
    within_7d: int = 0
    within_30d: int = 0
    older: int = 0
    unknown: int = 0
    median_age_days: float | None = None


class MarketStats(BaseModel):
    n_relevant: int = 0
    n_analysed: int = 0
    unique_employers: int = 0
    api_total_matches: int | None = None
    recency: RecencyStats = Field(default_factory=RecencyStats)
    top_employers: list[EmployerStat] = Field(default_factory=list)
    salary: SalaryStats = Field(default_factory=SalaryStats)
    skills: list[SkillStat] = Field(default_factory=list)
    title_counts: list[tuple[str, int]] = Field(default_factory=list)


# ---------------------------------------------------------------- final brief
class Insight(BaseModel):
    fact_key: str
    text: str
    confidence: Confidence
    supporting_postings: int = Field(description="Number of postings behind this insight")
    evidence_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: str = "year"
    low_p25: float
    median: float
    high_p75: float
    n_postings: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    label: OutlookLabel
    reason: str
    method: str = ("Evidence-limited heuristic on observed posting demand; it does NOT measure "
                   "candidate supply, talent scarcity or time-to-hire.")
    signals: dict[str, float | int | None] = Field(default_factory=dict)


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    clarifications: list[QA] = Field(default_factory=list)
    postings_retrieved: int = 0
    postings_after_dedup: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    broaden_retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    data_source: str = "Adzuna Jobs API"
    synthetic_data: bool = False


class SourceRef(BaseModel):
    posting_id: str
    title: str
    company: str | None = None
    url: str | None = None


class MarketBrief(BaseModel):
    request: str
    requirements: HiringRequirements
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: MarketStats
    sources: list[SourceRef] = Field(default_factory=list)
