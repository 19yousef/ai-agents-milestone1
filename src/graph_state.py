"""State of the LangGraph version and its transition table (Milestone 2).

  1. State        a TypedDict; a field that accumulates has a reducer
  2. adapters     graph state <-> the Milestone 1 AgentState, so build_context,
                  build_tool_context and apply_event are reused unchanged
  3. TRANSITIONS  (node, EVENT) -> next node, as data. src/graph.py writes the same
                  rows as path maps, and a test checks that the two are equal

The state holds only plain dicts, lists, strings and numbers, so a checkpoint can
store it. The database, files and model are NOT here: the nodes get them from a
closure (see Deps in src/graph.py).
"""

from __future__ import annotations

import operator
from typing import Annotated

from typing_extensions import TypedDict

from src.state import AgentState, UserMsg, ValidationRecord, apply_event


class State(TypedDict):
    # Identity: comes from the session, never from the model.
    user_id: str
    thread_id: str
    # Input and what the model sees. A returned list is APPENDED by the reducer.
    user_texts: Annotated[list[str], operator.add]   # the request, then every reply
    messages: Annotated[list[dict], operator.add]    # {role, content, tool_name}
    notes: list[str]                                 # copy of the user's saved notes (SessionMemory)
    file_path: str
    # The current tool request and its retries.
    request: dict                                    # {"tool": ..., "args": ...}
    attempts: int                                    # failed attempts of the CURRENT request
    last_failed_tool: str
    # Questions to the human.
    question: str
    questions_asked: int
    # What the code (not the model) recorded.
    validations: Annotated[dict, operator.or_]       # file -> newest record (dicts are MERGED)
    approved_batches: Annotated[list[str], operator.add]
    step: int                                        # tool calls so far (the budget counter)
    max_steps: int
    # Control and result.
    event: str                                       # what the last node decided; the edges read it
    stop_reason: str                                 # "" while running or paused
    answer: str
    tool_log: Annotated[list[dict], operator.add]    # one run_tool log entry per call
    trace: Annotated[list[str], operator.add]        # "NODE:EVENT" for every node that ran


# ---------------------------------------------------------------------------
# Input and adapters
# ---------------------------------------------------------------------------


def new_input(text: str, thread: AgentState) -> State:
    """The input of one run. `thread` comes from the ThreadStore: it carries the
    session's identity and the step budget."""
    first = apply_event(thread, UserMsg(content=text)).messages[-1]   # checks the length too
    return {"user_id": thread.user_id, "thread_id": thread.thread_id,
            "user_texts": [text], "messages": [first.model_dump()], "notes": [],
            "file_path": "", "request": {}, "attempts": 0, "last_failed_tool": "",
            "question": "", "questions_asked": 0, "validations": {}, "approved_batches": [],
            "step": 0, "max_steps": thread.max_steps,
            "event": "", "stop_reason": "", "answer": "", "tool_log": [], "trace": []}


def as_agent_state(state: State) -> AgentState:
    """The Milestone 1 functions expect an AgentState. Build one from the graph state."""
    return AgentState(
        thread_id=state["thread_id"], user_id=state["user_id"],
        step=state["step"], max_steps=state["max_steps"], messages=state["messages"],
        validations=[{k: record[k] for k in ValidationRecord.model_fields}
                     for record in state["validations"].values()],
        approved_batches=state["approved_batches"])


# ---------------------------------------------------------------------------
# The transition table
# ---------------------------------------------------------------------------

TOOL_NODES = ("profile_file", "apply_transform", "validate_data", "load_to_db")

TRANSITIONS: dict[tuple[str, str], str] = {
    # Pre-checks in code, before any tool or model call.
    ("precheck", "FILE_OK"): "profile_file",
    ("precheck", "FILE_MISSING"): "ask_user",
    ("precheck", "FILE_REJECTED"): "failed",
    ("precheck", "CLARIFY_LIMIT"): "stopped_clarify",
    # The model requests ...
    ("decide", "TOOL_REQUESTED"): "check_request",
    ("decide", "FINAL"): "report",
    ("decide", "CLARIFY"): "ask_user",
    ("decide", "CLARIFY_LIMIT"): "stopped_clarify",
    ("decide", "MODEL_FAILED"): "failed",
    # ... and the code decides.
    ("check_request", "RUN_PROFILE"): "profile_file",
    ("check_request", "RUN_TRANSFORM"): "apply_transform",
    ("check_request", "RUN_VALIDATE"): "validate_data",
    ("check_request", "RUN_LOAD"): "load_to_db",
    ("check_request", "NEEDS_APPROVAL"): "await_approval",
    ("check_request", "REQUEST_REJECTED"): "decide",
    ("check_request", "REPEATED_FAILURE"): "stopped_repeat",
    ("check_request", "BUDGET_EXHAUSTED"): "stopped_budget",
    # The two pauses.
    ("ask_user", "FILE_REPLIED"): "precheck",
    ("ask_user", "USER_REPLIED"): "decide",
    ("await_approval", "APPROVED"): "load_to_db",
    ("await_approval", "REJECTED"): "report",
}
# The four tool nodes share the same five rows. An error is an observation, so it
# goes back to the model (decide); only a safe-to-repeat failure loops on the node.
for _tool in TOOL_NODES:
    TRANSITIONS.update({
        (_tool, "STEP_OK"): "decide",
        (_tool, "STEP_RETRY"): _tool,
        (_tool, "STEP_FAILED"): "decide",
        (_tool, "REPEATED_FAILURE"): "stopped_repeat",
        (_tool, "BUDGET_EXHAUSTED"): "stopped_budget",
    })

# Terminal nodes -> the stop reason they report (the same names as in Milestone 1).
TERMINAL = {"report": "final", "failed": "tool_failure", "stopped_repeat": "repeated_failure",
            "stopped_budget": "step_budget", "stopped_clarify": "clarify"}
