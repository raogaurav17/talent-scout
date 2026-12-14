"""Brief construction: facts, confidence thresholds, outlook heuristic, number guard, Markdown rendering.

The LLM only *phrases* facts. Confidence tags, supporting counts, the salary band and the outlook label are
computed here, and any LLM text containing a number that is not in the facts is rejected.
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from .schemas import (BriefNarrative, Confidence, HiringOutlook, Insight, MarketBrief, MarketStats, Recommendations,
                      SalaryBand)

# ---- Confidence thresholds (justified in README): based on the number of postings behind a claim.
HIGH_N, MEDIUM_N = 30, 10
SPREAD_DOWNGRADE = 2.0   # p75/p25 above this => mixed pay evidence => one level lower
OUTLOOK_MIN_EVIDENCE = 10


def confidence_for(n: int, *, downgrade: bool = False) -> Confidence:
    level = 2 if n >= HIGH_N else 1 if n >= MEDIUM_N else 0
    if downgrade:
        level = max(level - 1, 0)
    return ("Low", "Medium", "High")[level]  # type: ignore[return-value]


class Fact(BaseModel):
    key: str
    text: str                 # deterministic sentence; the fallback insight text
    supporting_postings: int
    confidence: Confidence
    evidence_ids: list[str] = []


def _money(cur: str | None, v: float | None) -> str:
    return f"{cur} {round(v):,}" if v is not None else "n/a"


def build_facts(stats: MarketStats, *, skill_failure_ratio: float = 0.0) -> list[Fact]:
    n, s, rec = stats.n_relevant, stats.salary, stats.recency
    facts: list[Fact] = []
    demand = f"{n} unique, relevant postings were analysed from {stats.unique_employers} distinct employers."
    facts.append(Fact(key="demand", text=demand, supporting_postings=n, confidence=confidence_for(n)))
    known = n - rec.unknown
    if known:
        p7, p30 = round(100 * rec.within_7d / known), round(100 * rec.within_30d / known)
        facts.append(Fact(key="recency", supporting_postings=known, confidence=confidence_for(known),
                          text=(f"{rec.within_7d} of {known} dated postings ({p7}%) are under 7 days old and "
                                f"{rec.within_30d} ({p30}%) under 30 days; median age {rec.median_age_days} days.")))
    if stats.top_employers:
        top = ", ".join(f"{e.name} ({e.postings})" for e in stats.top_employers[:5])
        facts.append(Fact(key="employers", supporting_postings=n, confidence=confidence_for(n),
                          text=f"Top hiring employers by posting count: {top}."))
    has_salary_data = s.n_explicit > 0 or s.n_estimated > 0 or s.n_unsupported > 0
    if s.n_used >= 3 and s.median is not None:
        facts.append(Fact(key="salary", supporting_postings=s.n_used,
                          confidence=confidence_for(s.n_used, downgrade=bool(s.spread_ratio and s.spread_ratio > SPREAD_DOWNGRADE)),
                          text=(f"Across {s.n_used} postings with explicit pay, annualised in {s.currency}, the median is "
                                f"{_money(s.currency, s.median)} and the middle 50% spans {_money(s.currency, s.p25)} to "
                                f"{_money(s.currency, s.p75)}.")))
    elif not has_salary_data:
        salary_text = ("No relevant postings were available to assess salary." if n == 0 else
                       "The public feeds provide limited structured salary data; salary bands are unavailable.")
        facts.append(Fact(key="salary", supporting_postings=n, confidence="Low", text=salary_text))
    else:
        facts.append(Fact(key="salary", supporting_postings=s.n_used, confidence="Low",
                          text=f"Only {s.n_used} postings had usable explicit pay, too few for a reliable salary band."))
    if has_salary_data:
        disclosed = s.n_explicit + s.n_unsupported
        facts.append(Fact(key="pay_transparency", supporting_postings=n, confidence=confidence_for(n),
                                text=(f"{disclosed} of {n} postings ({round(s.disclosure_pct)}%) disclose salary; "
                                      f"{s.n_explicit} have usable explicit pay, {s.n_estimated} carry provider-estimated pay, "
                                      f"{s.n_missing} show none, and {s.n_unsupported} have unstructured pay or unsupported "
                                      f"currency/pay period. Only usable explicit pay is included in salary statistics.")))
    if stats.skills:
        top = ", ".join(f"{k.skill} ({k.postings}, {round(k.pct_of_analysed)}%)" for k in stats.skills[:6])
        facts.append(Fact(key="skills", supporting_postings=stats.n_analysed,
                          confidence=confidence_for(stats.n_analysed, downgrade=skill_failure_ratio > 0.2),
                          text=f"Most requested skills across {stats.n_analysed} analysed postings: {top}.",
                          evidence_ids=stats.skills[0].posting_ids[:25]))
    return facts


# ---- hiring outlook: transparent, evidence-limited heuristic
def compute_outlook(stats: MarketStats) -> HiringOutlook:
    n = stats.n_relevant
    known = n - stats.recency.unknown
    recent30 = (stats.recency.within_30d / known) if known else 0.0
    strict_skills = sum(1 for k in stats.skills if k.pct_of_analysed >= 50)
    signals = {"relevant_postings": n, "unique_employers": stats.unique_employers,
               "share_posted_30d": round(recent30, 2), "skills_required_by_majority": strict_skills}
    if n < OUTLOOK_MIN_EVIDENCE:
        return HiringOutlook(label="Competitive", signals=signals,
                             reason=f"Only {n} relevant postings found, so this default label is low-confidence and not a finding.")
    pts, why = 0, []
    if n >= HIGH_N and stats.unique_employers >= 15:
        pts += 1; why.append(f"{stats.unique_employers} different employers are advertising")
    if recent30 >= 0.6:
        pts += 1; why.append(f"{round(100 * recent30)}% of dated postings are under 30 days old")
    if strict_skills >= 3:
        pts += 1; why.append(f"{strict_skills} skills are demanded by a majority of postings")
    label = "Favourable" if pts <= 1 else "Competitive" if pts == 2 else "Hard to fill"
    reason = ("; ".join(why) if why else "demand signals in the sampled postings are modest") + f" ({pts}/3 demand signals)."
    return HiringOutlook(label=label, reason=reason[0].upper() + reason[1:], signals=signals)  # type: ignore[arg-type]


# ---- number guard against LLM-invented statistics
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    return {m.group().replace(",", "").rstrip(".") for m in _NUM_RE.finditer(text)}


def numbers_grounded(text: str, facts: list[Fact]) -> bool:
    allowed = set().union(*(numbers_in(f.text) for f in facts)) if facts else set()
    return all(x in allowed or (x.isdigit() and int(x) <= 3) for x in numbers_in(text))


def assemble_brief(*, request: str, requirements, stats: MarketStats, facts: list[Fact], narrative: BriefNarrative | None,
                   run_notes, sources, candidate_titles: list[str]) -> MarketBrief:
    texts = {i.fact_key: i.text for i in (narrative.insight_texts if narrative else [])}
    insights = []
    for f in facts:
        t = texts.get(f.key)
        use = t if t and numbers_grounded(t, facts) else f.text
        insights.append(Insight(fact_key=f.key, text=use, confidence=f.confidence,
                                supporting_postings=f.supporting_postings, evidence_ids=f.evidence_ids))
    outlook = compute_outlook(stats)
    fallback_summary = (f"{stats.n_relevant} relevant postings were analysed for {requirements.role or 'the role'} in "
                        f"{requirements.location or 'the requested location'}. Hiring outlook is {outlook.label} "
                        f"(evidence-limited heuristic).")
    summary = fallback_summary
    if narrative and narrative.summary.strip() and numbers_grounded(narrative.summary, facts + _outlook_facts(outlook)):
        summary = narrative.summary.strip()
    elif narrative:
        run_notes.warnings.append("LLM summary rejected (contained numbers not in computed facts); used template summary.")
    title = candidate_titles[0] if candidate_titles else (requirements.role or "")
    if narrative and narrative.recommended_title in candidate_titles:
        title = narrative.recommended_title
    s = stats.salary
    band = (SalaryBand(currency=s.currency, low_p25=s.p25, median=s.median, high_p75=s.p75, n_postings=s.n_used)
            if s.n_used >= 3 and s.median is not None and s.currency else None)
    rec = Recommendations(job_title=title, salary_band=band, top_skills=[k.skill for k in stats.skills[:6]])
    return MarketBrief(request=request, requirements=requirements, summary=summary, insights=insights,
                       recommendations=rec, hiring_outlook=outlook, run_notes=run_notes, stats=stats, sources=sources)


def _outlook_facts(o: HiringOutlook) -> list[Fact]:
    return [Fact(key="outlook", text=o.reason, supporting_postings=0, confidence="Low")]


def render_markdown(b: MarketBrief) -> str:
    n = b.run_notes
    L = []
    if n.synthetic_data:
        L += ["> ⚠️ **SYNTHETIC DATA: generated from test fixtures, NOT real job postings. Do not use as market evidence.**", ""]
    L += [f"# Talent Market Brief: {b.requirements.role} · {b.requirements.location}", "",
          f"**Request:** {b.request}", "", "## Summary", b.summary, "", "## Insights", ""]
    for i in b.insights:
        L.append(f"- **[{i.confidence}]** {i.text} _(based on {i.supporting_postings} postings)_")
    r, o = b.recommendations, b.hiring_outlook
    L += ["", "## Recommendations", f"- **Job title:** {r.job_title}"]
    if r.salary_band:
        sb = r.salary_band
        L.append(f"- **Salary band (per {sb.period}):** {sb.currency} {round(sb.low_p25):,} – {round(sb.high_p75):,} "
                 f"(median {round(sb.median):,}; {sb.n_postings} postings with explicit pay)")
    else:
        L.append("- **Salary band:** not enough explicit salary data to recommend one")
    L.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    L += ["", "## Hiring outlook", f"**{o.label}**: {o.reason}", "", f"_{o.method}_", "", "## Run notes",
          f"- Postings retrieved: {n.postings_retrieved}; after de-duplication: {n.postings_after_dedup}; relevant: "
          f"{n.postings_relevant}; analysed for skills: {n.postings_analysed}",
          f"- Search broadened {n.broaden_retries_used} time(s) (max 2)", f"- Data source: {n.data_source}"]
    if n.clarifications:
        L += ["", "### Clarifying questions and answers"]
        for qa in n.clarifications:
            L.append(f"- **Q:** {qa.question}  \n  **A:** {qa.answer}")
    for title, items in (("Assumptions", n.assumptions), ("Warnings", n.warnings), ("Limitations", n.limitations)):
        if items:
            L += ["", f"### {title}"] + [f"- {x}" for x in items]
    if b.sources:
        L += ["", "## Sources", ""]
        L += [f"- {s.title} ({s.company or 'unknown employer'}) — via "
              f"[{s.source_name}]({s.url})" if s.url else
              f"- {s.title} ({s.company or 'unknown employer'}) — via {s.source_name} (no URL)"
              for s in b.sources[:50]]
        if len(b.sources) > 50:
            L.append(f"- … and {len(b.sources) - 50} more in the JSON report")
    return "\n".join(L) + "\n"
