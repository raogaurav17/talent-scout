"""CLI: run the agent live (real LLM + keyless public job feeds) with an interactive clarification prompt."""
from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

from .llm import build_default_deps
from .runner import ScoutRunner


def main(argv=None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Talent Market Scout")
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--out", help="directory to write brief.json / brief.md / clarifications.json")
    a = ap.parse_args(argv)
    runner = ScoutRunner(build_default_deps())
    st = runner.start(a.request)
    while st.interrupt:
        qs = st.interrupt.get("questions") or []
        print("\nThe agent needs more information:", file=sys.stderr)
        answers = {q: input(f"  {q}\n  > ") for q in qs} if qs else {}
        st = runner.resume(st.thread_id, answers if qs else {"approved": True})
    write_outputs(st.values, a.out)
    print(st.values["brief_markdown"])
    return 0


def write_outputs(values: dict, out: str | None) -> None:
    if not out:
        return
    import pathlib
    d = pathlib.Path(out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "brief.json").write_text(json.dumps(values["brief"], indent=2, ensure_ascii=False))
    (d / "brief.md").write_text(values["brief_markdown"])
    if values.get("clarifications"):
        (d / "clarifications.json").write_text(json.dumps(values["clarifications"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
