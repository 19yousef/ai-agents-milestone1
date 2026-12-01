"""State, conversation history, persistent memory and context building (Milestone 1).

Three things are kept separate (lecture 3):
1. Application state  -> AgentState: one frozen object per thread (step, status,
   validation records, approvals). Changed ONLY by apply_event(), which returns a
   NEW state.
2. Conversation history -> ThreadStore: key = thread_id. Every thread has one
   owner (user_id); another user gets AccessDenied.
3. Persistent memory  -> MemoryStore: key = user_id (short notes). The agent sees
   it only through SessionMemory, whose methods take NO user_id: identity comes
   from the session, never from the model.

build_context() is the one function that decides what the model receives.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.tools import DBBackend, FileBackend, ToolContext, err, ok

# Shown to the model first. Never truncated. Deliberately contains no facts about
# the user's files, so the comparison measures what the HISTORY/NOTES carry.
SYSTEM_PROMPT = (
    "You are a data-cleaning agent for sales CSV files. Use only the allowed tools. "
    "Answer only from the information in this context; if a needed fact is missing, "
    "ask the user instead of guessing."
)

MAX_MESSAGE_CHARS = 4000   # a single message is capped when it enters the state
MAX_NOTE_CHARS = 200
MAX_NOTES_PER_USER = 20
MAX_STEPS_PER_RUN = 10    # proposal: at most 10 tool steps per run


def estimate_tokens(chars: int) -> int:
    """Rough token estimate used in the course: about 4 characters per token."""
    return math.ceil(chars / 4)


# ---------------------------------------------------------------------------
# 1. Application state
# ---------------------------------------------------------------------------


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(max_length=MAX_MESSAGE_CHARS)
    tool_name: Optional[str] = None


class ValidationRecord(BaseModel):
    """What load_to_db needs from a validate_data result (numbers from code)."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    file_path: str
    schema_name: str
    file_hash: str
    total_rows: int = Field(ge=0)
    valid_rows: int = Field(ge=0)
    rejected_pct: float = Field(ge=0, le=100)


class AgentState(BaseModel):
    """Immutable state of one conversation thread. Tuples (not lists/dicts) so
    nothing inside can be changed in place either."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    thread_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    step: int = Field(default=0, ge=0)            # tool calls in the current turn
    max_steps: int = Field(default=MAX_STEPS_PER_RUN, ge=1, le=50)
    status: Literal["running", "final", "clarify", "budget_exhausted", "failed"] = "running"
    messages: tuple[Message, ...] = ()
    summary: str = Field(default="", max_length=2000)
    validations: tuple[ValidationRecord, ...] = ()
    approved_batches: tuple[str, ...] = ()


# --- Events: the only way to change a state --------------------------------


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class UserMsg(_Event):
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class AssistantMsg(_Event):
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ToolResultMsg(_Event):
    tool_name: str = Field(min_length=1, max_length=40)
    result: dict  # the ok(...)/err(...) envelope returned by run_tool


class ValidationRecorded(_Event):
    record: ValidationRecord


class BatchApproved(_Event):
    """Comes from the human/session (e.g. a button), never from the model."""
    batch_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class SummaryUpdated(_Event):
    summary: str = Field(max_length=2000)


class Stop(_Event):
    status: Literal["final", "clarify", "failed"]
    reason: str = Field(default="", max_length=300)


Event = Union[UserMsg, AssistantMsg, ToolResultMsg, ValidationRecorded, BatchApproved,
              SummaryUpdated, Stop]


class StepBudgetExceeded(Exception):
    """A tool result arrived although the step budget is already used up."""


def _compact_result(result: dict) -> str:
    """Tool result as JSON text that fits in one message and stays valid JSON:
    long lists inside "data" (sample rows, errors, failed rows) are shortened
    first, so the fixed fields (paths, counts, hash) are always kept."""
    result = json.loads(json.dumps(result))   # deep copy
    content = json.dumps(result, ensure_ascii=False)
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    while len(content) > MAX_MESSAGE_CHARS:
        lists = [k for k, v in data.items() if isinstance(v, list) and v]
        if not lists:
            return content[: MAX_MESSAGE_CHARS - 3] + "..."   # last resort
        longest = max(lists, key=lambda k: len(json.dumps(data[k])))
        data[longest] = data[longest][: len(data[longest]) // 2]
        data["list_truncated"] = True
        content = json.dumps(result, ensure_ascii=False)
    return content


def apply_event(state: AgentState, event: Event) -> AgentState:
    """The ONLY function that changes state. Returns a NEW AgentState; the old
    one is never modified. The step budget is enforced here."""
    if isinstance(event, UserMsg):
        # A user message starts a new turn: the step counter and status reset.
        return state.model_copy(update={
            "messages": state.messages + (Message(role="user", content=event.content),),
            "step": 0, "status": "running"})

    if isinstance(event, AssistantMsg):
        return state.model_copy(update={
            "messages": state.messages + (Message(role="assistant", content=event.content),)})

    if isinstance(event, ToolResultMsg):
        if state.status != "running" or state.step >= state.max_steps:
            raise StepBudgetExceeded(
                f"no more tool calls allowed (status={state.status}, "
                f"step={state.step}/{state.max_steps})")
        content = _compact_result(event.result)
        step = state.step + 1
        return state.model_copy(update={
            "messages": state.messages + (Message(role="tool", content=content,
                                                  tool_name=event.tool_name),),
            "step": step,
            "status": "budget_exhausted" if step >= state.max_steps else "running"})

    if isinstance(event, ValidationRecorded):
        # One record per file: a newer validation replaces the older one.
        others = tuple(v for v in state.validations if v.file_path != event.record.file_path)
        return state.model_copy(update={"validations": others + (event.record,)})

    if isinstance(event, BatchApproved):
        if event.batch_id in state.approved_batches:
            return state
        return state.model_copy(update={
            "approved_batches": state.approved_batches + (event.batch_id,)})

    if isinstance(event, SummaryUpdated):
        return state.model_copy(update={"summary": event.summary})

    if isinstance(event, Stop):
        return state.model_copy(update={"status": event.status})

    raise TypeError(f"unknown event type: {type(event).__name__}")


def build_tool_context(state: AgentState, *, sandbox_root: Path, files: FileBackend,
                       db: DBBackend, **session_options) -> ToolContext:
    """Build the read-only ToolContext from the state before EACH tool call.
    The state is the single source of truth for validations and approvals."""
    return ToolContext(
        user_id=state.user_id, thread_id=state.thread_id, sandbox_root=sandbox_root,
        files=files, db=db,
        validations={v.file_path: v.model_dump() for v in state.validations},
        approved_batches=frozenset(state.approved_batches),
        **session_options)


# ---------------------------------------------------------------------------
# 2. Conversation history: ThreadStore (key = thread_id, owner = user_id)
# ---------------------------------------------------------------------------


class AccessDenied(Exception):
    """A session tried to read or write a thread that belongs to another user."""


class ThreadNotFound(KeyError):
    pass


class ThreadStore:
    """In-memory store of conversation threads (demo only, nothing on disk)."""

    def __init__(self):
        self._threads: dict[str, AgentState] = {}

    def create(self, thread_id: str, session_user_id: str,
               max_steps: int = MAX_STEPS_PER_RUN) -> AgentState:
        if thread_id in self._threads:
            raise ValueError(f"thread '{thread_id}' already exists")
        state = AgentState(thread_id=thread_id, user_id=session_user_id, max_steps=max_steps)
        self._threads[thread_id] = state
        return state

    def get(self, thread_id: str, session_user_id: str) -> AgentState:
        state = self._threads.get(thread_id)
        if state is None:
            raise ThreadNotFound(thread_id)
        if state.user_id != session_user_id:
            raise AccessDenied("this thread belongs to another user")
        return state

    def save(self, state: AgentState, session_user_id: str) -> None:
        """Store a new version of a thread. Only its owner may do this."""
        current = self.get(state.thread_id, session_user_id)   # checks owner
        if state.user_id != current.user_id:
            raise AccessDenied("a thread's owner cannot be changed")
        self._threads[state.thread_id] = state

    def thread_ids(self, session_user_id: str) -> list[str]:
        return [t for t, s in self._threads.items() if s.user_id == session_user_id]

    def delete_user(self, user_id: str) -> int:
        doomed = self.thread_ids(user_id)
        for t in doomed:
            del self._threads[t]
        return len(doomed)


# ---------------------------------------------------------------------------
# 3. Persistent memory: MemoryStore (key = user_id) + SessionMemory
# ---------------------------------------------------------------------------

# Minimal storage, no sensitive data: notes that look like e-mails or phone/ID
# numbers are refused.
_SENSITIVE = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}|\d{7,}")


class MemoryStore:
    """In-memory long-term notes per user (demo only)."""

    def __init__(self):
        self._notes: dict[str, list[str]] = {}

    def add(self, user_id: str, text: str) -> None:
        self._notes.setdefault(user_id, []).append(text)

    def notes(self, user_id: str) -> list[str]:
        return list(self._notes.get(user_id, []))

    def delete_user(self, user_id: str) -> int:
        return len(self._notes.pop(user_id, []))


class SaveNoteInput(BaseModel):
    # extra="forbid": a "user_id" (or anything else) sent by the model is rejected.
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=MAX_NOTE_CHARS)


class SessionMemory:
    """The agent's view of memory, bound to the session's user. There is no
    user_id parameter anywhere, so the model can't read or write another user."""

    def __init__(self, store: MemoryStore, session_user_id: str):
        self._store = store
        self._user_id = session_user_id

    def save_note(self, args: dict) -> dict:
        try:
            parsed = SaveNoteInput.model_validate(args)
        except ValidationError as e:
            problems = [{"field": ".".join(str(p) for p in x["loc"]) or "(root)",
                         "problem": x["msg"]} for x in e.errors()[:5]]
            return err("invalid_arguments", "note arguments failed validation", False,
                       {"problems": problems})
        if _SENSITIVE.search(parsed.text):
            return err("sensitive_data", "notes must not contain e-mails or ID/phone numbers",
                       False)
        if len(self._store.notes(self._user_id)) >= MAX_NOTES_PER_USER:
            return err("memory_full", f"at most {MAX_NOTES_PER_USER} notes per user", False)
        self._store.add(self._user_id, parsed.text)
        return ok({"saved": parsed.text})

    def list_notes(self) -> list[str]:
        return self._store.notes(self._user_id)


def delete_user_data(user_id: str, threads: ThreadStore, memory: MemoryStore) -> dict:
    """Remove ALL stored data of one user: their threads and their notes."""
    return {"threads_deleted": threads.delete_user(user_id),
            "notes_deleted": memory.delete_user(user_id)}


# ---------------------------------------------------------------------------
# Context building
# ---------------------------------------------------------------------------


class ContextPacket(BaseModel):
    """Exactly what the model receives, plus its measured size."""
    model_config = ConfigDict(frozen=True)
    strategy: str
    system: str
    notes: tuple[str, ...]
    messages: tuple[Message, ...]
    message_count: int     # history messages included (query counted if given)
    dropped: int           # history messages left out
    chars: int
    est_tokens: int

    def text(self) -> str:
        """All text the model sees, joined (used by the MOCK model)."""
        parts = [self.system, *self.notes, *(m.content for m in self.messages)]
        return "\n".join(parts)


def build_context(state: AgentState, notes: list[str], strategy: str = "full",
                  last_n: int = 4, budget_tokens: Optional[int] = None,
                  query: Optional[str] = None,
                  system_prompt: str = SYSTEM_PROMPT) -> ContextPacket:
    """Decide what goes to the model.

    strategy: "full"         -> whole history, no notes
              "last_n"       -> only the newest `last_n` messages, no notes
              "notes_last_n" -> the user's notes + the newest `last_n` messages
    The system prompt, the notes and the query are never truncated. If
    budget_tokens is set and exceeded, the OLDEST history messages are dropped
    first (the newest are kept)."""
    if strategy not in ("full", "last_n", "notes_last_n"):
        raise ValueError(f"unknown strategy '{strategy}'")
    if last_n < 0:
        raise ValueError("last_n must be >= 0")

    history = list(state.messages)
    if strategy in ("last_n", "notes_last_n"):
        history = history[-last_n:] if last_n else []
    used_notes = tuple(notes) if strategy == "notes_last_n" else ()
    fixed = [Message(role="user", content=query)] if query else []

    def size(msgs):
        return len(system_prompt) + sum(map(len, used_notes)) + sum(len(m.content) for m in msgs)

    if budget_tokens is not None:
        while history and estimate_tokens(size(history + fixed)) > budget_tokens:
            history.pop(0)   # drop the oldest; system prompt and notes stay

    included = history + fixed
    chars = size(included)
    return ContextPacket(
        strategy=strategy, system=system_prompt, notes=used_notes,
        messages=tuple(included), message_count=len(included),
        dropped=len(state.messages) - len(history),
        chars=chars, est_tokens=estimate_tokens(chars))
