"""Streamlit UI. Pause/resume is the graph's own interrupt(): the UI only renders st.interrupt and sends Command(resume=...)."""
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


@st.cache_resource
def get_runner(demo: bool) -> ScoutRunner:
    """Cached so the in-memory checkpointer survives Streamlit reruns (otherwise the paused thread would vanish)."""
    if demo:
        from talent_scout.testing.fakes import RuleBasedLLM, SyntheticJobsClient
        return ScoutRunner(Deps(llm=RuleBasedLLM(), jobs=SyntheticJobsClient(total=150, kind="swe"),
                                settings=Settings(), synthetic=True))
    return ScoutRunner(build_default_deps())


st.title("📊 Talent Market Scout")
demo = st.sidebar.toggle("Offline demo (SYNTHETIC data)", value=os.getenv("SCOUT_OFFLINE_DEMO") == "1",
                         help="Uses fake LLM + fake postings. For UI testing only; never real evidence.")
if demo:
    st.warning("Demo mode: all data is synthetic. Do not use these results as market evidence.")
elif not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("NVIDIA_API_KEY")):
    st.error("Missing LLM credentials. Set an LLM key in .env (see .env.example), or enable demo mode. Job feeds need no API key.")
    st.stop()

runner = get_runner(demo)
ss = st.session_state
ss.setdefault("thread_id", None)

with st.form("request_form"):
    req = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore, remote, INR")
    go = st.form_submit_button("Analyse market")
if go:
    if not req.strip():
        st.error("Please enter a hiring request.")
    else:
        ss.thread_id = runner.new_thread()
        ss.req_text = req
        ss.pending_start = True

def run_with_progress(**kw):
    box = st.status("Running agent…", expanded=True)
    try:
        for node in runner.stream(ss.thread_id, **kw):
            box.write(f"✔ {node.replace('_', ' ')}")
        box.update(label="Agent step finished", state="complete")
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
        qs = status.interrupt["questions"]
        st.info(f"I need a bit more detail (round {status.interrupt['round']}). Same run resumes with your answers.")
        with st.form(f"clar-{status.interrupt['round']}"):
            ans = {q: st.text_input(q) for q in qs}
            sent = st.form_submit_button("Continue")
        if sent:
            run_with_progress(resume=ans)
            st.rerun()
    elif status.interrupt:
        st.info("Review the search plan")
        st.json(status.interrupt["plan"])
        if st.button("Approve plan"):
            run_with_progress(resume={})
            st.rerun()
    elif status.done and status.values.get("brief"):
        b, md = status.values["brief"], status.values["brief_markdown"]
        if b["run_notes"]["synthetic_data"]:
            st.warning("SYNTHETIC DATA: not real job postings.")
        for w in b["run_notes"]["warnings"]:
            st.warning(w)
        st.subheader("Summary")
        st.write(b["summary"])
        o = b["hiring_outlook"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Hiring outlook (heuristic)", o["label"])
        c2.metric("Postings analysed", b["run_notes"]["postings_analysed"])
        c3.metric("Search broadened", f'{b["run_notes"]["broaden_retries_used"]}/2')
        st.caption(o["reason"] + " " + o["method"])
        band = b["recommendations"]["salary_band"]
        if band:
            st.subheader("Salary (annual, explicit pay only)")
            a, m, z = st.columns(3)
            a.metric("25th pct", f'{band["currency"]} {round(band["low_p25"]):,}')
            m.metric("Median", f'{band["currency"]} {round(band["median"]):,}')
            z.metric("75th pct", f'{band["currency"]} {round(band["high_p75"]):,}')
            st.caption(f'{band["n_postings"]} postings; disclosure {b["stats"]["salary"]["disclosure_pct"]}%')
        left, right = st.columns(2)
        with left:
            st.subheader("Top skills (share of analysed postings)")
            if b["stats"]["skills"]:
                df = pd.DataFrame(b["stats"]["skills"])[["skill", "pct_of_analysed"]].set_index("skill")
                st.bar_chart(df)
        with right:
            st.subheader("Top hiring employers")
            if b["stats"]["top_employers"]:
                st.dataframe(pd.DataFrame(b["stats"]["top_employers"]), hide_index=True)
        st.subheader("Insights")
        icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
        for i in b["insights"]:
            st.markdown(f'{icon[i["confidence"]]} **{i["confidence"]}**: {i["text"]} _(n={i["supporting_postings"]})_')
        with st.expander("Run notes, assumptions, Q&A"):
            st.markdown(md.split("## Run notes", 1)[-1])
        with st.expander(f'Source evidence ({len(b["sources"])} postings)'):
            st.dataframe(
                pd.DataFrame(b["sources"]),
                column_config={"url": st.column_config.LinkColumn("Job listing", display_text="Open")},
                hide_index=True,
            )
        d1, d2 = st.columns(2)
        d1.download_button("Download JSON", json.dumps(b, indent=2), "market_brief.json", "application/json")
        d2.download_button("Download Markdown", md, "market_brief.md", "text/markdown")
