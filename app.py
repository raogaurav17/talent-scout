"""Streamlit UI. Pause/resume is the graph's own interrupt(): the UI only renders st.interrupt and sends Command(resume=...)."""
import html
import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from talent_scout.config import Settings
from talent_scout.llm import Deps, build_default_deps
from talent_scout.runner import ScoutRunner

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #172b3a;
        --muted: #647789;
        --line: #e4ebf0;
        --canvas: #f5f8fa;
        --teal: #087f8c;
        --teal-dark: #076a75;
        --teal-soft: #e7f5f5;
        --navy: #14324a;
    }
    [data-testid="stAppViewContainer"] { background: var(--canvas); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1180px; padding: 1.15rem 2rem 4rem; }
    [data-testid="stSidebar"] {
        background: #fff;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -0.035em; }
    h2 { font-size: 1.35rem !important; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stTextInput"] input {
        min-height: 3rem;
        background: #fff !important;
        border: 1px solid #d5e0e7;
        border-radius: 9px;
        color: var(--ink) !important;
    }
    [data-testid="stTextInput"] input::placeholder { color: #8293a1 !important; opacity: 1; }
    [data-testid="stTextInput"] input:focus {
        border-color: var(--teal);
        box-shadow: 0 0 0 2px #087f8c20;
    }
    .stButton > button, [data-testid="stFormSubmitButton"] button,
    [data-testid="stDownloadButton"] > button {
        border-radius: 8px;
        font-weight: 650;
        min-height: 2.7rem;
        transition: all .15s ease;
    }
    .stButton > button, [data-testid="stDownloadButton"] > button {
        background: #fff !important;
        border-color: #d5e0e7 !important;
        color: var(--ink) !important;
    }
    [data-testid="stFormSubmitButton"] button {
        background: var(--teal) !important;
        border-color: var(--teal) !important;
        color: #fff !important;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background: var(--teal-dark) !important;
        border-color: var(--teal-dark) !important;
        color: #fff !important;
    }
    [data-testid="stFormSubmitButton"] button p { color: #fff !important; }
    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 2px 8px #18344a08;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .82rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.55rem; }
    [data-testid="stDataFrame"] {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 10px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 10px;
    }
    [data-testid="stAlert"] {
        border-radius: 10px;
        background: #fff8e8 !important;
        border: 1px solid #f0dfb3;
        color: #624c1c !important;
    }
    [data-testid="stAlert"] [data-testid="stAlertContainer"] {
        background: #fff8e8 !important;
        color: #624c1c !important;
    }
    [data-testid="stAlert"] p { color: #624c1c !important; }
    .app-topbar {
        display: flex; align-items: center; gap: .8rem;
        padding: .25rem 0 1.15rem; margin-bottom: 2.2rem;
        border-bottom: 1px solid var(--line);
    }
    .brand-mark {
        display: grid; place-items: center; width: 2.45rem; height: 2.45rem;
        border-radius: 9px; color: white; background: var(--navy);
        font-size: .88rem; font-weight: 800; letter-spacing: -.04em;
    }
    .brand-name { color: var(--ink); font-weight: 750; font-size: 1rem; }
    .brand-caption { color: var(--muted); font-size: .76rem; margin-top: .12rem; }
    .topbar-signal {
        margin-left: auto; display: inline-flex; align-items: center; gap: .45rem;
        border: 1px solid var(--line); background: #fff; color: #536b7d;
        border-radius: 999px; padding: .42rem .75rem; font-size: .76rem;
    }
    .signal-dot { width: .45rem; height: .45rem; border-radius: 50%; background: #19a477; }
    .page-kicker, .section-kicker {
        color: var(--teal); font-size: .7rem; font-weight: 750;
        letter-spacing: .12em; text-transform: uppercase;
    }
    .page-heading {
        color: var(--ink); font-weight: 760; font-size: clamp(2rem, 3.5vw, 2.8rem);
        line-height: 1.12; letter-spacing: -.055em; margin: .55rem 0 .65rem;
    }
    .page-lede { color: #607385; font-size: 1.04rem; line-height: 1.65; max-width: 760px; }
    .panel-heading { color: var(--ink); font-weight: 700; font-size: 1.03rem; }
    .panel-copy { color: var(--muted); font-size: .87rem; line-height: 1.55; }
    .report-heading {
        display: flex; align-items: flex-start; justify-content: space-between;
        gap: 1.2rem; background: linear-gradient(120deg, #fff, #f8fcfc);
        border: 1px solid var(--line); border-radius: 14px; padding: 1.5rem 1.6rem;
        margin: .35rem 0 1.25rem; box-shadow: 0 4px 16px #18344a08;
    }
    .report-title { color: var(--ink); font-weight: 750; font-size: 1.55rem; letter-spacing: -.04em; margin: .35rem 0; }
    .report-subtitle { color: var(--muted); font-size: .9rem; }
    .outlook-chip {
        display: inline-flex; white-space: nowrap; border-radius: 999px;
        padding: .45rem .75rem; font-size: .78rem; font-weight: 700;
        background: var(--teal-soft); color: #087079; border: 1px solid #c9e8e8;
    }
    .outlook-chip.competitive { background: #fff4df; color: #94620b; border-color: #f2dfb6; }
    .outlook-chip.hard { background: #fff0ed; color: #a44c3f; border-color: #f2d3cc; }
    .summary-card {
        border-left: 3px solid var(--teal); background: #fff; color: #344b5d;
        border-radius: 0 10px 10px 0; padding: .95rem 1.1rem;
        line-height: 1.65; margin: .3rem 0 1.3rem;
    }
    .insight-card {
        background: #fff; border: 1px solid var(--line); border-radius: 10px;
        padding: .9rem 1rem; margin: .55rem 0;
    }
    .insight-copy { color: #344b5d; line-height: 1.55; }
    .insight-meta { display: flex; align-items: center; gap: .55rem; margin-bottom: .45rem; }
    .confidence {
        display: inline-block; border-radius: 999px; padding: .2rem .55rem;
        font-size: .68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em;
    }
    .confidence.high { color: #08734f; background: #e8f6ef; }
    .confidence.medium { color: #8d640e; background: #fff5dc; }
    .confidence.low { color: #6a7884; background: #eff3f5; }
    .support-count { color: var(--muted); font-size: .76rem; }
    .salary-card {
        background: #fff; border: 1px solid var(--line); border-radius: 10px;
        padding: 1rem 1.1rem;
    }
    .salary-label { color: var(--muted); font-size: .75rem; }
    .salary-value { color: var(--ink); font-weight: 740; font-size: 1.2rem; margin-top: .3rem; }
    @media (max-width: 700px) {
        .block-container { padding: .8rem 1rem 3rem; }
        .app-topbar { margin-bottom: 1.5rem; }
        .topbar-signal { display: none; }
        .report-heading { padding: 1.1rem; flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_runner(demo: bool) -> ScoutRunner:
    """Cached so the in-memory checkpointer survives Streamlit reruns (otherwise the paused thread would vanish)."""
    if demo:
        from talent_scout.testing.fakes import RuleBasedLLM, SyntheticJobsClient
        return ScoutRunner(Deps(llm=RuleBasedLLM(), jobs=SyntheticJobsClient(total=150, kind="swe"),
                                settings=Settings(), synthetic=True))
    return ScoutRunner(build_default_deps())


def escaped(value: object) -> str:
    return html.escape(str(value), quote=True)


st.markdown(
    """
    <div class="app-topbar">
      <div class="brand-mark">TS</div>
      <div>
        <div class="brand-name">Talent Market Scout</div>
        <div class="brand-caption">Evidence-led hiring insights</div>
      </div>
      <div class="topbar-signal"><span class="signal-dot"></span> Public market signals</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Talent Market Scout")
st.sidebar.caption("Turn a hiring brief into a clear, evidence-backed market snapshot.")
demo = st.sidebar.toggle(
    "Offline demo",
    value=os.getenv("SCOUT_OFFLINE_DEMO") == "1",
    help="Uses synthetic LLM responses and job postings for UI testing only.",
)
if demo:
    st.sidebar.info("Demo mode uses synthetic data. Results are not market evidence.")
st.sidebar.markdown("---")
st.sidebar.markdown("**What you’ll get**")
st.sidebar.caption("Observed posting demand, commonly requested skills, hiring signals, and disclosed salary ranges.")
st.sidebar.caption("Results include source links and confidence context.")

st.markdown('<div class="page-kicker">Hiring market intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="page-heading">Make your next hiring move with confidence.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-lede">Explore observed employer demand, skills, and compensation signals for a role and location. '
    'Start with a simple brief — the scout will ask for any details it needs.</div>',
    unsafe_allow_html=True,
)
st.write("")

if not demo and not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("NVIDIA_API_KEY")):
    st.error("LLM credentials are not configured. Add a provider key in .env or turn on Offline demo to preview the app.")
    st.stop()

runner = get_runner(demo)
ss = st.session_state
ss.setdefault("thread_id", None)

with st.container(border=True):
    st.markdown('<div class="panel-heading">Start a market scan</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-copy">Include a job title and location. You can add seniority, work arrangement, or currency too.</div>',
        unsafe_allow_html=True,
    )
    with st.form("request_form"):
        req = st.text_input(
            "Hiring request",
            placeholder="e.g. Senior Data Analyst, Bangalore, hybrid, INR",
            label_visibility="collapsed",
        )
        go = st.form_submit_button("Analyse market", type="primary", use_container_width=True)
if go:
    if not req.strip():
        st.error("Please enter a hiring request.")
    else:
        ss.thread_id = runner.new_thread()
        ss.req_text = req
        ss.pending_start = True


def run_with_progress(**kw):
    box = st.status("Analysing the market…", expanded=True)
    try:
        for node in runner.stream(ss.thread_id, **kw):
            box.write(f"Completed: {node.replace('_', ' ')}")
        box.update(label="Market scan complete", state="complete")
    except Exception as e:  # never show a stack trace or secrets
        box.update(label="Run failed", state="error")
        st.error(f"The run failed: {type(e).__name__}. Check logs and credentials, then retry.")
        ss.thread_id = None


if ss.get("pending_start"):
    ss.pending_start = False
    run_with_progress(request=ss.req_text)

if ss.thread_id:
    status = runner.status(ss.thread_id)
    if status.interrupt and status.interrupt.get("type") == "clarification":
        questions = status.interrupt["questions"]
        st.markdown('<div class="section-kicker">A little more detail</div>', unsafe_allow_html=True)
        st.subheader("Help us make this search more precise")
        st.caption(f"Your analysis is saved. Answer these questions to continue (round {status.interrupt['round']}).")
        with st.form(f"clar-{status.interrupt['round']}"):
            answers = {q: st.text_input(q) for q in questions}
            sent = st.form_submit_button("Continue analysis", type="primary")
        if sent:
            run_with_progress(resume=answers)
            st.rerun()
    elif status.interrupt:
        st.markdown('<div class="section-kicker">Review before searching</div>', unsafe_allow_html=True)
        st.subheader("Your search plan")
        st.caption("Approve the proposed plan to continue, or review its details below.")
        with st.expander("View plan details"):
            st.json(status.interrupt["plan"])
        if st.button("Approve search plan", type="primary"):
            run_with_progress(resume={})
            st.rerun()
    elif status.done and status.values.get("brief"):
        brief, markdown = status.values["brief"], status.values["brief_markdown"]
        if brief["run_notes"]["synthetic_data"]:
            st.warning("SYNTHETIC DATA — these sample postings are not real market evidence.")
        for warning in brief["run_notes"]["warnings"]:
            st.warning(warning)

        requirements = brief["requirements"]
        outlook = brief["hiring_outlook"]
        outlook_label = outlook["label"]
        chip_class = (
            "hard" if outlook_label == "Hard to fill"
            else "competitive" if outlook_label == "Competitive"
            else ""
        )
        title = requirements.get("role") or "Market brief"
        location = requirements.get("location") or "Location not specified"
        st.markdown(
            f'<div class="report-heading"><div><div class="section-kicker">Market brief</div>'
            f'<div class="report-title">{escaped(title)}</div>'
            f'<div class="report-subtitle">{escaped(location)} · Based on observed public job postings</div>'
            f'</div><span class="outlook-chip {chip_class}">Outlook: {escaped(outlook_label)}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="summary-card">{escaped(brief["summary"])}</div>', unsafe_allow_html=True)

        notes = brief["run_notes"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Relevant postings", notes["postings_relevant"])
        col2.metric("Postings analysed", notes["postings_analysed"])
        col3.metric("Search expansions", f'{notes["broaden_retries_used"]} / 2')
        st.caption(f'{outlook["reason"]} {outlook["method"]}')

        band = brief["recommendations"]["salary_band"]
        if band:
            st.markdown('<div class="section-kicker">Compensation</div>', unsafe_allow_html=True)
            st.subheader("Annual salary range")
            salary_columns = st.columns(3)
            salary_items = (
                ("25th percentile", band["low_p25"]),
                ("Median", band["median"]),
                ("75th percentile", band["high_p75"]),
            )
            for column, (label, amount) in zip(salary_columns, salary_items):
                with column:
                    st.markdown(
                        f'<div class="salary-card"><div class="salary-label">{escaped(label)}</div>'
                        f'<div class="salary-value">{escaped(band["currency"])} {round(amount):,}</div></div>',
                        unsafe_allow_html=True,
                    )
            st.caption(
                f'{band["n_postings"]} postings with explicit pay · '
                f'{brief["stats"]["salary"]["disclosure_pct"]}% of analysed postings disclosed salary'
            )

        st.markdown('<div class="section-kicker">Demand signals</div>', unsafe_allow_html=True)
        st.subheader("Skills and employers")
        left, right = st.columns([1.15, 0.85])
        with left:
            st.markdown("**Most requested skills**")
            if brief["stats"]["skills"]:
                skills = pd.DataFrame(brief["stats"]["skills"])[["skill", "pct_of_analysed"]].set_index("skill")
                st.bar_chart(skills, x_label=None, y_label="Share of analysed postings (%)", color="#087f8c")
            else:
                st.caption("No skills data is available for this sample.")
        with right:
            st.markdown("**Top hiring employers**")
            employers = brief["stats"]["top_employers"]
            if employers:
                st.dataframe(pd.DataFrame(employers), hide_index=True, use_container_width=True)
            else:
                st.caption("No employer data is available for this sample.")

        st.markdown('<div class="section-kicker">Evidence-backed takeaways</div>', unsafe_allow_html=True)
        st.subheader("Market insights")
        for insight in brief["insights"]:
            confidence = insight["confidence"].lower()
            st.markdown(
                f'<div class="insight-card"><div class="insight-meta">'
                f'<span class="confidence {confidence}">{escaped(insight["confidence"])} confidence</span>'
                f'<span class="support-count">{insight["supporting_postings"]} supporting postings</span></div>'
                f'<div class="insight-copy">{escaped(insight["text"])}</div></div>',
                unsafe_allow_html=True,
            )

        with st.expander("Methodology, assumptions and run notes"):
            st.markdown(markdown.split("## Run notes", 1)[-1])
        with st.expander(f'Source evidence · {len(brief["sources"])} postings'):
            st.dataframe(
                pd.DataFrame(brief["sources"]),
                column_config={"url": st.column_config.LinkColumn("Job listing", display_text="Open")},
                hide_index=True,
                use_container_width=True,
            )
        st.markdown("#### Export this brief")
        download_json, download_markdown = st.columns(2)
        download_json.download_button(
            "Download JSON",
            json.dumps(brief, indent=2),
            "market_brief.json",
            "application/json",
            use_container_width=True,
        )
        download_markdown.download_button(
            "Download Markdown",
            markdown,
            "market_brief.md",
            "text/markdown",
            use_container_width=True,
        )
