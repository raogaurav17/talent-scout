import pytest

from talent_scout.analysis import (dedupe_postings, normalize_salary, normalize_skill, percentile, salary_stats,
                                   skill_in_text, compute_market_stats)
from talent_scout.schemas import JobPosting


def P(i="1", title="Data Analyst", company="Acme", loc="Bangalore", cc="in", **kw):
    return JobPosting(id=i, title=title, company=company, location=loc, country_code=cc, **kw)


def test_percentile_matches_linear_interpolation():
    v = [10, 20, 30, 40]
    assert percentile(v, 50) == 25
    assert percentile(v, 25) == 17.5
    assert percentile(v, 75) == 32.5
    assert percentile([7], 90) == 7
    with pytest.raises(ValueError):
        percentile([], 50)


def test_salary_missing_estimated_inconsistent_explicit():
    assert normalize_salary(P()).status == "missing"
    assert normalize_salary(P(salary_min=1e6, salary_max=2e6, salary_is_predicted=True)).status == "estimated"
    assert normalize_salary(P(salary_min=2e6, salary_max=1e6)).status == "inconsistent"
    assert normalize_salary(P(salary_min=-5, salary_max=10)).status == "inconsistent"
    r = normalize_salary(P(salary_min=600000, salary_max=800000))
    assert r.status == "explicit" and r.annual_mid == 700000 and r.currency == "INR"


def test_hourly_converted_to_annual_and_unsupported_currency():
    r = normalize_salary(P(cc="us", salary_min=30, salary_max=40))
    assert r.status == "explicit" and r.hourly_converted and r.annual_mid == 35 * 2080
    assert normalize_salary(P(cc="xx", salary_min=1, salary_max=2)).status == "unsupported"
    assert normalize_salary(P(cc="us", salary_min=5_000_000, salary_max=6_000_000)).status == "inconsistent"


def test_provider_salary_currency_and_period_are_used():
    monthly = normalize_salary(P(cc="xx", salary_min=9000, salary_max=12000,
                                 salary_currency="USD", salary_period="monthly"))
    assert monthly.status == "explicit" and monthly.currency == "USD"
    assert monthly.annual_mid == 126000
    unknown_period = normalize_salary(P(cc="us", salary_min=90000, salary_max=100000,
                                        salary_period="daily"))
    assert unknown_period.status == "unsupported"
    assert normalize_salary(P(cc="us", salary_text="$90,000 - $110,000")).status == "unsupported"
    stats = salary_stats([P(cc="us", salary_text="$90,000 - $110,000")])
    assert stats.n_unsupported == 1 and stats.n_missing == 0 and stats.disclosure_pct == 100


def test_salary_stats_single_currency_and_disclosure():
    ps = [P(str(i), salary_min=100000 + i * 10000, salary_max=120000 + i * 10000, cc="us") for i in range(5)]
    ps += [P("m1", cc="us"), P("e1", cc="us", salary_min=1, salary_max=2, salary_is_predicted=True),
           P("g1", cc="gb", salary_min=50000, salary_max=60000)]
    s = salary_stats(ps)
    assert s.currency == "USD" and s.n_used == 5 and s.n_other_currency == 1
    assert s.median == 130000 and s.n_estimated == 1 and s.n_missing == 1
    assert s.disclosure_pct == round(100 * 6 / 8, 1)          # explicit (incl. GBP) / all postings


def test_salary_stats_too_few_for_band_and_none():
    s = salary_stats([P("1", cc="us", salary_min=90000, salary_max=100000)])
    assert s.median is None and s.n_used == 1
    assert salary_stats([P("1")]).currency is None
    assert salary_stats([]).disclosure_pct == 0.0


def test_skill_alias_normalisation():
    assert normalize_skill("Postgres") == normalize_skill("PostgreSQL") == "PostgreSQL"
    assert normalize_skill("power bi") == normalize_skill("PowerBI") == "Power BI"
    assert normalize_skill("k8s") == "Kubernetes"
    assert normalize_skill("") is None


def test_skill_must_appear_in_text():
    assert skill_in_text("Postgres", "we use PostgreSQL daily")
    assert not skill_in_text("Kubernetes", "we use PostgreSQL daily")
    assert skill_in_text("C++", "strong C++ skills")
    assert not skill_in_text("Java", "JavaScript only")          # word-boundary safe


def test_dedupe_by_id_and_by_normalised_attributes_and_salary_merge():
    a = P("1", title="Data Analyst", company="Acme Inc.")
    b = P("1", title="Different", company="Other")                       # same id
    c = P("2", title="data  analyst", company="ACME INC", salary_min=1e6, salary_max=2e6)  # same attributes
    d = P("3", title="Data Analyst", company="Beta")
    out, removed = dedupe_postings([a, b, c, d])
    assert [p.id for p in out] == ["1", "3"] and removed == 2
    assert out[0].salary_min == 1e6                                      # salary kept from the duplicate


def test_skills_counted_once_per_posting_and_unknown_ids_ignored():
    ps = [P("1"), P("2")]
    st = compute_market_stats(ps, {"1": ["SQL", "sql", "Postgres", "PostgreSQL"], "2": ["SQL"], "ghost": ["SQL"]})
    sql = next(s for s in st.skills if s.skill == "SQL")
    assert sql.postings == 2 and st.n_analysed == 2
    assert next(s for s in st.skills if s.skill == "PostgreSQL").postings == 1
