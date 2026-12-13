"""Generate the two sample runs through the REAL graph using synthetic fixtures (no API keys needed).

OUTPUT IS SYNTHETIC. It demonstrates graph behaviour (clear path, interrupt/resume), not market facts.
For real samples run:  python -m talent_scout.cli "Data Analyst, Bangalore" --out samples/real_data_analyst_bangalore
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from talent_scout.cli import write_outputs
from talent_scout.config import Settings
from talent_scout.llm import Deps
from talent_scout.runner import ScoutRunner
from talent_scout.testing.fakes import RuleBasedLLM, SyntheticAdzunaClient

ROOT = pathlib.Path(__file__).resolve().parents[1] / "samples"


def run(name, request, kind, answers=None):
    deps = Deps(llm=RuleBasedLLM(), adzuna=SyntheticAdzunaClient(total=150, kind=kind), settings=Settings(), synthetic=True)
    runner = ScoutRunner(deps)
    st = runner.start(request)
    transcript = []
    while st.interrupt:
        qs = st.interrupt["questions"]
        ans = dict(zip(qs, answers[len(transcript):len(transcript) + len(qs)]))
        transcript.append({"round": st.interrupt["round"], "questions": qs, "answers": ans})
        st = runner.resume(st.thread_id, ans)
    out = ROOT / name
    write_outputs(st.values, str(out))
    (out / "README.md").write_text("**SYNTHETIC SAMPLE**: produced with test fixtures (no real postings, no real LLM). "
                                   "It shows graph behaviour only. See the main README to generate real samples.\n")
    if transcript:
        (out / "clarification_transcript.json").write_text(json.dumps(transcript, indent=2))
    print(name, "->", st.values["brief"]["hiring_outlook"]["label"], f"(thread {st.thread_id})")


run("synthetic_clear_data_analyst_bangalore", "Data Analyst, Bangalore", "data")
run("synthetic_ambiguous_engineer_texas", "Engineer, Texas", "swe", ["Software Engineer", "Houston"])
