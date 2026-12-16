"""The Milestone 1 agent as a LangGraph StateGraph (Milestone 2).

    precheck -> profile_file -> decide -> check_request -> <tool node> -> decide ...
                                  |             |-> await_approval -> load_to_db
                                  |-> ask_user -> decide
                                  |-> report -> END

The model REQUESTS (decide), the code DECIDES (check_request, run_tool). A node
returns only a PARTIAL update plus an `event`; the path maps pick the next node.
Reused from Milestone 1 without a rewrite: run_tool and check (src/tools.py),
build_context, build_tool_context and apply_event (src/state.py), MockModel
(src/agent.py, the plain-Python loop kept as the lesson 4 baseline).

All langgraph imports of the project are in this file.
"""

from __future__ import annotations

import functools
import json
import posixpath
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError  # noqa: F401  (tests import it from here)
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.agent import CONTEXT_LAST_N, ModelAdapter, date_format_from_text
from src.graph_state import TERMINAL, State, as_agent_state, new_input
from src.state import (_SENSITIVE, MAX_MESSAGE_CHARS, MemoryStore, SessionMemory, ThreadStore,
                       ToolResultMsg, apply_event, build_context, build_tool_context)
from src.tools import (APPROVAL_THRESHOLD_PCT, REGISTRY, DBBackend, FileBackend, ToolContext,
                       ToolError, backoff_delay, check, max_attempts, record_from_validation,
                       run_tool)

MAX_QUESTIONS = 2             # after two questions without progress the run stops
MAX_FILE_BYTES = 1_000_000    # generous for the 5,000 rows allowed by the proposal
FILE_RE = re.compile(r"data/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+")


@dataclass(frozen=True)
class Deps:
    """What the nodes need but a checkpoint must not store. Passed by closure."""
    model: ModelAdapter
    files: FileBackend
    db: DBBackend
    memory: MemoryStore
    sandbox_root: Path
    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    def tool_context(self, state: State) -> ToolContext:
        """Rebuilt from the state before EACH call. One attempt per call: the graph
        does the retrying, so every attempt is visible in the trace."""
        return build_tool_context(as_agent_state(state), sandbox_root=self.sandbox_root,
                                  files=self.files, db=self.db, sleep=self.sleep,
                                  rng=self.rng, max_attempts_override=1)


def traced(name: str):
    """Adds one "NODE:EVENT" line to the trace for every node that runs."""
    def deco(fn: Callable[[State], dict]):
        @functools.wraps(fn)
        def wrapper(state: State) -> dict:
            upd = fn(state)
            label = f"{name.upper()}:{upd['event']}" if "event" in upd else name.upper()
            return {**upd, "trace": [label]}
        return wrapper
    return deco


# ---------------------------------------------------------------------------
# Helpers shared by several nodes
# ---------------------------------------------------------------------------


def budget_used_up(state: State) -> bool:
    return state["step"] >= state["max_steps"]


def ask(state: State, question: str, event: str) -> dict:
    """Prepare a question for ask_user, or stop if we already asked too often."""
    if state["questions_asked"] >= MAX_QUESTIONS:
        return {"answer": f"Stopped without loading: still unanswered: {question}",
                "event": "CLARIFY_LIMIT"}
    return {"question": question, "questions_asked": state["questions_asked"] + 1, "event": event}


def redact(result: dict) -> dict:
    """Sample rows can hold unmasked personal fields, so they never enter the state
    (and therefore never reach a checkpoint, a trace or the model)."""
    data = result.get("data", {})
    if "sample" not in data:
        return result
    return {**result, "data": {**data, "sample": f"({len(data['sample'])} rows redacted)"}}


def observe(state: State, tool: str, result: dict, log: list[dict],
            ok_event: str, failed_event: str) -> dict:
    """Turn a finished tool call into a partial update: one step used, one message."""
    # apply_event shortens a long result and enforces the budget a second time.
    after = apply_event(as_agent_state(state),
                        ToolResultMsg(tool_name=tool[:40] or "?", result=redact(result)))
    upd = {"step": after.step, "attempts": 0, "messages": [after.messages[-1].model_dump()],
           "tool_log": log}
    if result["status"] == "ok":
        return {**upd, "last_failed_tool": "", "event": ok_event}
    repeated = tool == state["last_failed_tool"]
    return {**upd, "last_failed_tool": tool,
            "event": "REPEATED_FAILURE" if repeated else failed_event}


# ---------------------------------------------------------------------------
# Nodes. Each one returns a PARTIAL update.
# ---------------------------------------------------------------------------


def make_precheck_node(deps: Deps):
    @traced("precheck")
    def precheck(state: State) -> dict:
        """Code only: is a file named, allowed, present and of a sane size?"""
        match = FILE_RE.search(state["user_texts"][-1])
        if not match:
            return ask(state, "Which CSV or Parquet file in data/ should I clean?", "FILE_MISSING")
        args = {"file_path": match.group(0)}
        if not args["file_path"].endswith((".csv", ".parquet")):
            return {"answer": "Only .csv and .parquet files are supported.",
                    "event": "FILE_REJECTED"}
        try:
            check("profile_file", args, deps.tool_context(state))       # sandbox rules
        except ToolError as e:
            return {"answer": f"The file was rejected: {e.message}.", "event": "FILE_REJECTED"}
        path = Path(deps.sandbox_root) / args["file_path"]
        if not path.is_file():
            return {"answer": f"File not found: {args['file_path']}.", "event": "FILE_REJECTED"}
        if path.stat().st_size > MAX_FILE_BYTES:
            return {"answer": f"The file is larger than {MAX_FILE_BYTES} bytes.",
                    "event": "FILE_REJECTED"}
        return {**args, "request": {"tool": "profile_file", "args": args},
                "notes": SessionMemory(deps.memory, state["user_id"]).list_notes(),
                "event": "FILE_OK"}
    return precheck


def make_decide_node(deps: Deps):
    @traced("decide")
    def decide(state: State) -> dict:
        """The model sees the context and REQUESTS the next action. Nothing runs here."""
        # The newest reply travels as build_context's `query`: always included and never
        # counted in last_n, so it cannot push the last tool result out of the context.
        reply = state["user_texts"][-1] if state["questions_asked"] else None
        context = build_context(as_agent_state(state), state["notes"], strategy="notes_last_n",
                                last_n=CONTEXT_LAST_N, query=reply)
        decision = deps.model.decide(context)
        if decision.kind == "tool_call":
            return {"request": {"tool": decision.tool or "", "args": decision.args or {}},
                    "attempts": 0, "event": "TOOL_REQUESTED"}
        if decision.kind == "final":
            return {"answer": decision.text, "event": "FINAL"}
        if decision.kind == "clarify":
            return ask(state, decision.text, "CLARIFY")
        return {"answer": decision.text, "event": "MODEL_FAILED"}
    return decide


RUN_EVENTS = {"profile_file": "RUN_PROFILE", "apply_transform": "RUN_TRANSFORM",
              "validate_data": "RUN_VALIDATE", "load_to_db": "RUN_LOAD"}


def make_check_request_node(deps: Deps):
    @traced("check_request")
    def check_request(state: State) -> dict:
        """Code validates the model's request and decides whether a human must approve."""
        if budget_used_up(state):                    # a rejected request costs a step too
            return {"event": "BUDGET_EXHAUSTED"}
        tool, args = state["request"]["tool"], state["request"]["args"]
        ctx = deps.tool_context(state)
        try:
            check(tool, args, ctx)
        except ToolError:
            # run_tool makes the same check, so it rejects without executing anything.
            # Calling it gives the usual error envelope and log entry.
            log: list[dict] = []
            result = run_tool(tool, args, ctx, step=state["step"] + 1, trace=log)
            return observe(state, tool, result, log, "REQUEST_REJECTED", "REQUEST_REJECTED")
        if tool == "load_to_db" and args["batch_id"] not in state["approved_batches"]:
            # Numbers recorded by the code, not claimed by the model. load_to_db checks
            # the same rules again, so skipping this gate still could not load the data.
            record = state["validations"][posixpath.normpath(args["file_path"])]
            reasons = []
            if record["rejected_pct"] > APPROVAL_THRESHOLD_PCT:
                reasons.append(f"{record['rejected_pct']}% of the rows were rejected "
                               f"(limit {APPROVAL_THRESHOLD_PCT}%)")
            if record["extra_columns"]:
                reasons.append(f"columns not in the table: {', '.join(record['extra_columns'])}")
            if reasons:
                return {"question": f"Approve loading {record['valid_rows']} of "
                                    f"{record['total_rows']} rows (batch {args['batch_id']})? "
                                    + "; ".join(reasons),
                        "event": "NEEDS_APPROVAL"}
        return {"event": RUN_EVENTS[tool]}
    return check_request


def make_tool_node(name: str, deps: Deps):
    """One node per tool. The graph retries by coming back to the same node."""
    @traced(name)
    def tool_node(state: State) -> dict:
        if budget_used_up(state):                    # the budget is checked FIRST
            return {"event": "BUDGET_EXHAUSTED"}
        ctx = deps.tool_context(state)
        if state["attempts"] > 0:                    # this is a retry: back off before it
            ctx.sleep(backoff_delay(ctx, state["attempts"]))
        log: list[dict] = []
        result = run_tool(name, state["request"]["args"], ctx, step=state["step"] + 1, trace=log)
        attempt = state["attempts"] + 1
        log[0]["attempts"] = attempt                 # count across the graph's retries

        # "retryable" already respects the tool's policy: it is False for a load_to_db
        # timeout. The limit per tool also comes from the REGISTRY.
        if (result["status"] == "error" and result["error"]["retryable"]
                and attempt < max_attempts(REGISTRY[name])):
            return {"step": state["step"] + 1, "attempts": attempt, "tool_log": log,
                    "event": "STEP_RETRY"}

        upd = observe(state, name, result, log, "STEP_OK", "STEP_FAILED")
        if name == "validate_data" and result["status"] == "ok":
            record = {**record_from_validation(result["data"]),
                      "extra_columns": result["data"]["extra_columns"]}
            upd["validations"] = {record["file_path"]: record}
        return upd
    return tool_node


# The two pauses. After a resume the node starts again from its first line, so anything
# before interrupt() would run twice: interrupt() is always the first statement.


def make_ask_user_node(deps: Deps):
    @traced("ask_user")
    def ask_user(state: State) -> dict:
        reply = str(interrupt({"question": state["question"]}))
        memory = SessionMemory(deps.memory, state["user_id"])
        # Only a date format is worth remembering. save_note refuses sensitive text.
        if date_format_from_text(reply) and reply not in memory.list_notes():
            memory.save_note({"text": reply})
        return {"user_texts": [reply], "notes": memory.list_notes(), "question": "",
                "event": "USER_REPLIED" if state["file_path"] else "FILE_REPLIED"}
    return ask_user


@traced("await_approval")
def await_approval(state: State) -> dict:
    decision = interrupt({"question": state["question"]})
    if decision is True:             # only a real True: bool("no") would be True as well
        return {"approved_batches": [state["request"]["args"]["batch_id"]], "question": "",
                "event": "APPROVED"}
    return {"question": "", "event": "REJECTED"}


@traced("report")
def report(state: State) -> dict:
    """Final answer: the model's sentence plus numbers counted by the code."""
    if state["event"] == "REJECTED":
        text = "The load was not approved, so nothing was loaded."
    else:
        text = state["answer"]
    n = {"read": 0, "duplicates": 0, "invalid": 0, "loaded": 0, "verified": 0}
    for m in state["messages"]:
        if m["role"] == "user":                      # a new request: count from zero
            n = dict.fromkeys(n, 0)
            continue
        try:
            data = json.loads(m["content"]).get("data", {})
        except json.JSONDecodeError:                 # a result that was cut to fit
            continue
        if m["tool_name"] == "profile_file" and data:
            n["read"] = data["row_count"]
        elif data.get("operation") == "drop_duplicates":
            n["duplicates"] += data["rows_changed"]
        elif m["tool_name"] == "validate_data" and data:
            n["invalid"] = data["rejected_rows"]
        elif m["tool_name"] == "load_to_db" and data:
            n.update(loaded=data["rows_loaded"], verified=data["rows_verified"])
    numbers = (f"Counted by code: {n['read']} rows read, {n['duplicates']} duplicates removed, "
               f"{n['invalid']} invalid rows found, {n['loaded']} loaded, "
               f"{n['verified']} verified.")
    return {"answer": f"{text} {numbers}", "stop_reason": TERMINAL["report"],
            "event": "ANSWER_SENT"}


def make_terminal_node(name: str, message: str):
    @traced(name)
    def node(state: State) -> dict:
        return {"answer": state["answer"] or message, "stop_reason": TERMINAL[name]}
    return node


# ---------------------------------------------------------------------------
# Edges. One dict per source node; every entry is one row of TRANSITIONS.
# ---------------------------------------------------------------------------

AFTER_PRECHECK = {"FILE_OK": "profile_file", "FILE_MISSING": "ask_user",
                  "FILE_REJECTED": "failed", "CLARIFY_LIMIT": "stopped_clarify"}
AFTER_DECIDE = {"TOOL_REQUESTED": "check_request", "FINAL": "report", "CLARIFY": "ask_user",
                "CLARIFY_LIMIT": "stopped_clarify", "MODEL_FAILED": "failed"}
AFTER_CHECK = {"RUN_PROFILE": "profile_file", "RUN_TRANSFORM": "apply_transform",
               "RUN_VALIDATE": "validate_data", "RUN_LOAD": "load_to_db",
               "NEEDS_APPROVAL": "await_approval", "REQUEST_REJECTED": "decide",
               "REPEATED_FAILURE": "stopped_repeat", "BUDGET_EXHAUSTED": "stopped_budget"}
AFTER_ASK_USER = {"FILE_REPLIED": "precheck", "USER_REPLIED": "decide"}
AFTER_APPROVAL = {"APPROVED": "load_to_db", "REJECTED": "report"}


def after_tool(name: str) -> dict[str, str]:
    return {"STEP_OK": "decide", "STEP_RETRY": name, "STEP_FAILED": "decide",
            "REPEATED_FAILURE": "stopped_repeat", "BUDGET_EXHAUSTED": "stopped_budget"}


PATH_MAPS = {"precheck": AFTER_PRECHECK, "decide": AFTER_DECIDE, "check_request": AFTER_CHECK,
             "ask_user": AFTER_ASK_USER, "await_approval": AFTER_APPROVAL,
             **{name: after_tool(name) for name in REGISTRY}}


def by_event(state: State) -> str:
    """The routing function: the node already decided the event, the map picks the node."""
    return state["event"]


def build_graph(deps: Deps, checkpointer: Optional[Any] = None):
    """Build and compile. The checkpointer defaults to a fresh InMemorySaver, because
    interrupt() needs one."""
    b = StateGraph(State)
    b.add_node("precheck", make_precheck_node(deps))
    b.add_node("decide", make_decide_node(deps))
    b.add_node("check_request", make_check_request_node(deps))
    for name in REGISTRY:                            # the four approved tools
        b.add_node(name, make_tool_node(name, deps))
    b.add_node("ask_user", make_ask_user_node(deps))
    b.add_node("await_approval", await_approval)
    b.add_node("report", report)
    b.add_node("failed", make_terminal_node("failed", "Stopped: a tool failed."))
    b.add_node("stopped_repeat", make_terminal_node(
        "stopped_repeat", "Stopped: the same tool failed twice in a row."))
    b.add_node("stopped_budget", make_terminal_node(
        "stopped_budget", "Stopped: the step budget is used up."))
    b.add_node("stopped_clarify", make_terminal_node(
        "stopped_clarify", "Stopped: a needed detail is still missing."))

    b.add_edge(START, "precheck")
    for source, path_map in PATH_MAPS.items():
        b.add_conditional_edges(source, by_event, path_map)
    for terminal in TERMINAL:
        b.add_edge(terminal, END)
    return b.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


# ---------------------------------------------------------------------------
# Running and resuming. The ThreadStore says who owns a thread.
# ---------------------------------------------------------------------------


def run_config(thread_id: str, max_steps: int) -> dict:
    """The ONE place that sets recursion_limit. One step needs at most three nodes
    (decide, check_request, tool) and a run adds a few more, so our step budget always
    stops the run first. The limit is only a safety net against a bug in the graph."""
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 3 * max_steps + 10}


class PersonalDataError(ValueError):
    """The text holds an e-mail or a phone/ID number, so it was not stored anywhere."""


def check_user_text(text: str) -> None:
    """Runs BEFORE a text enters the graph: LangGraph checkpoints the input and the resume
    value, so a check inside a node would be too late. The text is refused, not edited."""
    if len(text) > MAX_MESSAGE_CHARS:
        raise ValueError(f"at most {MAX_MESSAGE_CHARS} characters, please")
    if _SENSITIVE.search(FILE_RE.sub("", text)):     # a file name may contain a long date
        raise PersonalDataError("please leave out e-mail addresses and phone/ID numbers")


def prepare_start(text: str, *, threads: ThreadStore, thread_id: str, user_id: str) -> tuple:
    """(input, config) of a new run, for graph.invoke or graph.stream."""
    thread = threads.get(thread_id, user_id)         # AccessDenied for another user
    check_user_text(text)
    return new_input(text, thread), run_config(thread_id, thread.max_steps)


def prepare_resume(value: Any, *, threads: ThreadStore, thread_id: str, user_id: str) -> tuple:
    """(input, config) that continue a paused run with the human's reply or approval. Only
    the owner may do this: a resume can approve a database load."""
    thread = threads.get(thread_id, user_id)
    if isinstance(value, str):
        check_user_text(value)
    return Command(resume=value), run_config(thread_id, thread.max_steps)


def start_run(graph, text: str, **session) -> dict:
    """Start a run. Returns the final state, or the paused state with "__interrupt__"."""
    return graph.invoke(*prepare_start(text, **session))


def resume_run(graph, value: Any, **session) -> dict:
    return graph.invoke(*prepare_resume(value, **session))
