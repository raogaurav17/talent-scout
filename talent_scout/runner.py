"""Thin helper used by the CLI, Streamlit UI and tests: start / resume a run on a thread."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Iterator

from langgraph.types import Command

from .graph import build_graph
from .llm import Deps


@dataclass
class RunStatus:
    thread_id: str
    interrupt: dict | None = None
    values: dict = field(default_factory=dict)
    done: bool = False


class ScoutRunner:
    def __init__(self, deps: Deps, checkpointer=None):
        self.graph = build_graph(deps, checkpointer)

    def _cfg(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}  # hard bound on supersteps

    def new_thread(self) -> str:
        return f"scout-{uuid.uuid4()}"

    def stream(self, thread_id: str, *, request: str | None = None, resume=None) -> Iterator[str]:
        """Yield node names as they finish. Pass request to start, or resume=<answers> to continue the SAME thread."""
        inp = Command(resume=resume) if request is None else {"request": request}
        for chunk in self.graph.stream(inp, self._cfg(thread_id), stream_mode="updates"):
            for node in chunk:
                if node != "__interrupt__":
                    yield node

    def status(self, thread_id: str) -> RunStatus:
        snap = self.graph.get_state(self._cfg(thread_id))
        intr = next((i.value for t in snap.tasks for i in t.interrupts), None)
        return RunStatus(thread_id, intr, dict(snap.values), done=not snap.next)

    def start(self, request: str, thread_id: str | None = None) -> RunStatus:
        if not request or not request.strip():
            raise ValueError("Hiring request is empty")
        tid = thread_id or self.new_thread()
        for _ in self.stream(tid, request=request.strip()):
            pass
        return self.status(tid)

    def resume(self, thread_id: str, answer) -> RunStatus:
        for _ in self.stream(thread_id, resume=answer):
            pass
        return self.status(thread_id)
