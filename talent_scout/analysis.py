"""Deterministic business logic: salary normalisation, percentiles, dedup, skills, market statistics.

No LLM here. Every number in the brief originates in this module.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from .schemas import (EmployerStat, JobPosting, MarketStats, RecencyStats, SalaryStats, SkillStat)

HOURS_PER_YEAR = 2080
CURRENCY_BY_COUNTRY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "nz": "NZD", "sg": "SGD",
                       "de": "EUR", "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
                       "pl": "PLN", "br": "BRL", "mx": "MXN", "za": "ZAR", "ch": "CHF"}
# Rough *plausibility* bounds for ANNUAL pay (used only to reject garbage, never to convert currencies).
PLAUSIBLE_ANNUAL = {"USD": (10_000, 1_000_000), "GBP": (8_000, 800_000), "EUR": (8_000, 800_000),
                    "CAD": (10_000, 1_000_000), "AUD": (10_000, 1_000_000), "NZD": (10_000, 1_000_000),
                    "SGD": (10_000, 1_000_000), "CHF": (10_000, 1_000_000), "INR": (100_000, 60_000_000),
                    "PLN": (20_000, 2_000_000), "BRL": (10_000, 2_000_000), "MXN": (40_000, 8_000_000),
                    "ZAR": (50_000, 8_000_000)}
HOURLY_BELOW = {c: lo / 20 for c, (lo, _) in PLAUSIBLE_ANNUAL.items()}  # value below this => assume hourly


# ------------------------------------------------------------------ salary
class SalaryRecord:
    __slots__ = ("status", "currency", "annual_mid", "hourly_converted")

    def __init__(self, status: str, currency: str | None = None, annual_mid: float | None = None,
                 hourly_converted: bool = False):
        self.status, self.currency, self.annual_mid, self.hourly_converted = status, currency, annual_mid, hourly_converted


def normalize_salary(p: JobPosting) -> SalaryRecord:
    """status: missing | estimated | inconsistent | unsupported | explicit."""
    if p.salary_min is None and p.salary_max is None:
        return SalaryRecord("unsupported" if p.salary_text else "missing")
    if p.salary_is_predicted:
        return SalaryRecord("estimated")
    cur = (p.salary_currency or CURRENCY_BY_COUNTRY.get(p.country_code) or "").upper()
    if not cur:
        return SalaryRecord("unsupported")
    lo, hi = p.salary_min, p.salary_max
    if lo is not None and hi is not None and lo > hi:
        return SalaryRecord("inconsistent", cur)
    vals = [v for v in (lo, hi) if v is not None]
    if any(v <= 0 for v in vals):
        return SalaryRecord("inconsistent", cur)
    mid = sum(vals) / len(vals)
    period = (p.salary_period or "").lower()
    annual_factors = {"annual": 1, "year": 1, "yearly": 1, "monthly": 12, "weekly": 52,
                      "fortnightly": 26, "hourly": HOURS_PER_YEAR}
    if period and period not in annual_factors:
        return SalaryRecord("unsupported", cur)
    hourly = period == "hourly"
    if period:
        mid *= annual_factors[period]
    elif mid < HOURLY_BELOW.get(cur, 0):
        mid *= HOURS_PER_YEAR
        hourly = True
    if cur not in PLAUSIBLE_ANNUAL:
        return SalaryRecord("unsupported", cur)
    lo_b, hi_b = PLAUSIBLE_ANNUAL[cur]
    if not (lo_b <= mid <= hi_b):
        return SalaryRecord("inconsistent", cur)
    return SalaryRecord("explicit", cur, mid, hourly)


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile (same as numpy default), q in [0, 100]."""
    if not sorted_vals:
        raise ValueError("empty")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * q / 100
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def salary_stats(postings: list[JobPosting], preferred_currency: str | None = None, min_n: int = 3) -> SalaryStats:
    recs = [normalize_salary(p) for p in postings]
    s = SalaryStats()
    s.n_estimated = sum(r.status == "estimated" for r in recs)
    s.n_missing = sum(r.status == "missing" for r in recs)
    s.n_unsupported = sum(r.status == "unsupported" for r in recs)
    s.n_inconsistent = sum(r.status == "inconsistent" for r in recs)
    explicit = [r for r in recs if r.status == "explicit"]
    s.n_explicit = len(explicit)
    s.n_hourly_converted = sum(r.hourly_converted for r in explicit)
    s.disclosure_pct = round(100 * (s.n_explicit + s.n_unsupported) / len(postings), 1) if postings else 0.0
    if not explicit:
        return s
    counts = Counter(r.currency for r in explicit)
    cur = preferred_currency if preferred_currency in counts else counts.most_common(1)[0][0]
    s.currency = cur
    same = sorted(r.annual_mid for r in explicit if r.currency == cur)
    s.n_other_currency = len(explicit) - len(same)  # excluded: no FX conversion is invented
    if len(same) >= min_n:
        s.n_used = len(same)
        s.p25, s.median, s.p75 = percentile(same, 25), percentile(same, 50), percentile(same, 75)
        s.spread_ratio = round(s.p75 / s.p25, 2) if s.p25 else None
    else:
        s.n_used = len(same)
    return s


# ------------------------------------------------------------------ dedup
def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe_postings(postings: list[JobPosting]) -> tuple[list[JobPosting], int]:
    """Drop repeats by stable id, then by normalised (title, company, location)."""
    seen_ids: dict[str, JobPosting] = {}
    seen_keys: dict[tuple, JobPosting] = {}
    out: list[JobPosting] = []
    removed = 0
    for p in postings:
        key = (_norm(p.title), _norm(p.company), _norm(p.location))
        first = seen_ids.get(p.id) or (seen_keys.get(key) if key[1] else None)
        if first is not None:
            removed += 1
            if first.salary_min is None and first.salary_max is None and (p.salary_min or p.salary_max):
                first.salary_min, first.salary_max, first.salary_is_predicted = p.salary_min, p.salary_max, p.salary_is_predicted
            continue
        seen_ids[p.id] = p
        seen_keys[key] = p
        out.append(p)
    return out, removed


# ------------------------------------------------------------------ skills
ALIASES: dict[str, list[str]] = {
    "SQL": ["sql", "structured query language"], "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql"], "Python": ["python", "python3"], "R": [], "Excel": ["excel", "ms excel", "microsoft excel"],
    "Power BI": ["power bi", "powerbi", "power-bi"], "Tableau": ["tableau"], "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript", "ts"], "Java": ["java"], "C++": ["c++", "cpp"], "Go": ["golang"],
    "Kubernetes": ["kubernetes", "k8s"], "Docker": ["docker"], "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"], "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Machine Learning": ["machine learning", "ml"], "Statistics": ["statistics", "statistical analysis"],
    "Pandas": ["pandas"], "NumPy": ["numpy"], "Spark": ["spark", "apache spark", "pyspark"],
    "Looker": ["looker", "looker studio"], "ETL": ["etl", "elt"], "Git": ["git", "github"],
    "React": ["react", "reactjs", "react.js"], "Node.js": ["node.js", "nodejs", "node"], "REST APIs": ["rest api", "rest apis", "restful"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboards", "dashboarding"],
    "Communication": ["communication skills", "communication"], "A/B Testing": ["a/b testing", "ab testing"],
}
_ALIAS_TO_CANON = {v: k for k, vs in ALIASES.items() for v in vs}
_ALIAS_TO_CANON.update({k.lower(): k for k in ALIASES})


def normalize_skill(raw: str) -> str | None:
    s = re.sub(r"\s+", " ", (raw or "").strip().strip(".,;:()[]\"'")).lower()
    if not s or len(s) > 40:
        return None
    if s in _ALIAS_TO_CANON:
        return _ALIAS_TO_CANON[s]
    return raw.strip() if any(c.isupper() for c in raw) else s.title()


def skill_in_text(skill: str, text: str) -> bool:
    """Anti-hallucination check: a skill is accepted only if it (or an alias) literally appears in the posting."""
    canon = normalize_skill(skill)
    if not canon:
        return False
    forms = {canon.lower(), skill.strip().lower(), *ALIASES.get(canon, [])}
    t = text.lower()
    return any(re.search(rf"(?<![\w+#]){re.escape(f)}(?![\w+#])", t) for f in forms if f)


# ------------------------------------------------------------------ market statistics
def compute_market_stats(postings: list[JobPosting], extractions: dict[str, list[str]], *, now: datetime | None = None,
                         preferred_currency: str | None = None, top_skills: int = 15) -> MarketStats:
    """extractions: posting_id -> canonical skills (already verified). Skills counted once per unique posting."""
    now = now or datetime.now(timezone.utc)
    by_id = {p.id: p for p in postings}
    st = MarketStats(n_relevant=len(postings))
    # employers
    emp = Counter()
    display: dict[str, str] = {}
    for p in postings:
        k = _norm(p.company)
        if k and k not in {"confidential", "unknown", "n a"}:
            emp[k] += 1
            display.setdefault(k, p.company or k)
    st.unique_employers = len(emp)
    st.top_employers = [EmployerStat(name=display[k], postings=n) for k, n in emp.most_common(10)]
    # recency
    ages = []
    r = RecencyStats()
    for p in postings:
        if p.created is None:
            r.unknown += 1
            continue
        c = p.created if p.created.tzinfo else p.created.replace(tzinfo=timezone.utc)
        age = max((now - c).total_seconds() / 86400, 0)
        ages.append(age)
        r.within_7d += age <= 7
        r.within_30d += age <= 30
        r.older += age > 30
    r.median_age_days = round(statistics.median(ages), 1) if ages else None
    st.recency = r
    # salary
    st.salary = salary_stats(postings, preferred_currency)
    # skills (dict keyed by posting id => a posting can never be double counted)
    analysed = {pid: sk for pid, sk in extractions.items() if pid in by_id}
    st.n_analysed = len(analysed)
    cnt: dict[str, set[str]] = {}
    for pid, sk in analysed.items():
        for s in set(filter(None, (normalize_skill(x) for x in sk))):
            cnt.setdefault(s, set()).add(pid)
    ranked = sorted(cnt.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:top_skills]
    st.skills = [SkillStat(skill=s, postings=len(ids), pct_of_analysed=round(100 * len(ids) / len(analysed), 1),
                           posting_ids=sorted(ids)) for s, ids in ranked]
    tc, tdisp = Counter(), {}
    for p in postings:
        tc[_norm(p.title)] += 1
        tdisp.setdefault(_norm(p.title), p.title)
    st.title_counts = [(tdisp[k], n) for k, n in tc.most_common(5)]
    return st
