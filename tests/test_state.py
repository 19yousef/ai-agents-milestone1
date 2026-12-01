"""Tests for src/state.py and src/compare_context.py (all in-memory, MOCK model)."""

import math

import pytest
from pydantic import ValidationError

from conftest import clean
from src.compare_context import EXPECTED_ANSWER, run_comparison
from src.state import (AccessDenied, AgentState, AssistantMsg, BatchApproved, MemoryStore,
                       SessionMemory, StepBudgetExceeded, Stop, SummaryUpdated, ThreadNotFound,
                       ThreadStore, ToolResultMsg, UserMsg, ValidationRecorded, apply_event,
                       build_context, build_tool_context, delete_user_data, SYSTEM_PROMPT)
from src.tools import record_from_validation, run_tool


def add_messages(state, *texts):
    for t in texts:
        state = apply_event(state, UserMsg(content=t))
    return state


@pytest.fixture
def stores():
    """Two users (alice, bob) with one thread and one note each."""
    threads, memory = ThreadStore(), MemoryStore()
    for user, thread in [("alice", "t_alice"), ("bob", "t_bob")]:
        s = threads.create(thread, user)
        threads.save(add_messages(s, f"{user} message 1", f"{user} message 2"), user)
        SessionMemory(memory, user).save_note({"text": f"{user} prefers ISO dates"})
    return threads, memory


# ===========================================================================
# Isolation
# ===========================================================================


def test_two_threads_and_users_do_not_mix(stores):
    threads, _ = stores
    a = threads.get("t_alice", "alice")
    b = threads.get("t_bob", "bob")
    assert [m.content for m in a.messages] == ["alice message 1", "alice message 2"]
    assert [m.content for m in b.messages] == ["bob message 1", "bob message 2"]
    # Two threads of the SAME user don't mix either.
    second = threads.create("t_alice_2", "alice")
    threads.save(add_messages(second, "other topic"), "alice")
    assert len(threads.get("t_alice", "alice").messages) == 2
    assert [m.content for m in threads.get("t_alice_2", "alice").messages] == ["other topic"]


def test_access_to_another_users_thread_is_rejected(stores):
    threads, _ = stores
    with pytest.raises(AccessDenied):
        threads.get("t_alice", "bob")
    # Bob also cannot overwrite Alice's thread, even with a state he built himself.
    forged = AgentState(thread_id="t_alice", user_id="bob")
    with pytest.raises(AccessDenied):
        threads.save(forged, "bob")
    alice_state = threads.get("t_alice", "alice")
    with pytest.raises(AccessDenied):
        threads.save(apply_event(alice_state, UserMsg(content="injected")), "bob")
    assert len(threads.get("t_alice", "alice").messages) == 2
    assert threads.thread_ids("bob") == ["t_bob"]
    with pytest.raises(ThreadNotFound):
        threads.get("t_missing", "alice")


def test_one_users_notes_are_invisible_to_another(stores):
    _, memory = stores
    assert SessionMemory(memory, "alice").list_notes() == ["alice prefers ISO dates"]
    assert SessionMemory(memory, "bob").list_notes() == ["bob prefers ISO dates"]
    assert SessionMemory(memory, "carol").list_notes() == []


def test_delete_user_data_removes_all_of_one_user_only(stores):
    threads, memory = stores
    threads.create("t_alice_2", "alice")
    result = delete_user_data("alice", threads, memory)
    assert result == {"threads_deleted": 2, "notes_deleted": 1}
    assert threads.thread_ids("alice") == []
    assert SessionMemory(memory, "alice").list_notes() == []
    with pytest.raises(ThreadNotFound):
        threads.get("t_alice", "alice")
    # Bob is untouched.
    assert len(threads.get("t_bob", "bob").messages) == 2
    assert SessionMemory(memory, "bob").list_notes() == ["bob prefers ISO dates"]


def test_memory_rejects_unexpected_user_id_field(stores):
    _, memory = stores
    res = SessionMemory(memory, "alice").save_note({"text": "hack", "user_id": "bob"})
    assert res["status"] == "error" and res["error"]["type"] == "invalid_arguments"
    assert SessionMemory(memory, "bob").list_notes() == ["bob prefers ISO dates"]
    assert SessionMemory(memory, "alice").list_notes() == ["alice prefers ISO dates"]


def test_memory_refuses_sensitive_data():
    memory = MemoryStore()
    session = SessionMemory(memory, "alice")
    for text in ["my mail is alice@example.com", "my id is 123456789"]:
        assert session.save_note({"text": text})["error"]["type"] == "sensitive_data"
    assert session.list_notes() == []


# ===========================================================================
# apply_event: immutability and step budget
# ===========================================================================


def test_apply_event_returns_new_state_and_old_is_not_mutated():
    old = AgentState(thread_id="t1", user_id="alice")
    new = apply_event(old, UserMsg(content="hello"))
    assert new is not old
    assert old.messages == () and len(new.messages) == 1
    with pytest.raises(ValidationError):           # frozen: no in-place changes
        new.step = 5
    newer = apply_event(new, AssistantMsg(content="hi"))
    assert len(new.messages) == 1 and len(newer.messages) == 2


def test_step_budget_is_enforced_in_apply_event():
    state = AgentState(thread_id="t1", user_id="alice", max_steps=2)
    state = apply_event(state, UserMsg(content="clean my file"))
    result = {"status": "ok", "data": {}}
    state = apply_event(state, ToolResultMsg(tool_name="profile_file", result=result))
    assert (state.step, state.status) == (1, "running")
    state = apply_event(state, ToolResultMsg(tool_name="validate_data", result=result))
    assert (state.step, state.status) == (2, "budget_exhausted")
    with pytest.raises(StepBudgetExceeded):
        apply_event(state, ToolResultMsg(tool_name="load_to_db", result=result))
    # A new user message starts a new turn with a fresh budget.
    state = apply_event(state, UserMsg(content="continue"))
    assert (state.step, state.status) == (0, "running")


def test_default_step_budget_is_10_per_run():
    assert ThreadStore().create("t1", "alice").max_steps == 10
    assert AgentState(thread_id="t1", user_id="alice").max_steps == 10


def test_oversized_tool_result_is_shortened_but_stays_valid_json():
    import json
    big = {"status": "ok", "data": {"file_path": "work/x.csv", "file_hash": "h" * 64,
                                    "errors": [{"row": i, "problem": "x" * 80}
                                               for i in range(200)]}}
    state = apply_event(AgentState(thread_id="t1", user_id="alice"),
                        ToolResultMsg(tool_name="validate_data", result=big))
    content = state.messages[-1].content
    parsed = json.loads(content)                       # still valid JSON
    assert len(content) <= 4000
    assert parsed["data"]["file_hash"] == "h" * 64      # fixed fields kept
    assert parsed["data"]["list_truncated"] is True and len(parsed["data"]["errors"]) < 200


def test_no_tool_results_after_stop():
    state = apply_event(AgentState(thread_id="t1", user_id="alice"), Stop(status="clarify"))
    assert state.status == "clarify"
    with pytest.raises(StepBudgetExceeded):
        apply_event(state, ToolResultMsg(tool_name="profile_file", result={"status": "ok"}))


def test_summary_and_approval_events():
    state = AgentState(thread_id="t1", user_id="alice")
    state = apply_event(state, SummaryUpdated(summary="dates are dd/mm/yyyy"))
    state = apply_event(state, BatchApproved(batch_id="batch_0001"))
    state = apply_event(state, BatchApproved(batch_id="batch_0001"))   # no duplicates
    assert state.summary == "dates are dd/mm/yyyy"
    assert state.approved_batches == ("batch_0001",)
    with pytest.raises(ValidationError):
        BatchApproved(batch_id="x; DROP")


# ===========================================================================
# State is the single source of truth for the tools' context
# ===========================================================================


def test_tool_context_is_built_from_state_and_load_uses_it(make_ctx, sandbox):
    base = make_ctx()
    path = clean(base, "data/sales_tool_failure.csv")
    state = AgentState(thread_id="t1", user_id="alice")

    def ctx_from(s):
        return build_tool_context(s, sandbox_root=sandbox, files=base.files, db=base.db,
                                  sleep=base.sleep)

    # Not validated in the state yet -> load is refused.
    res = run_tool("load_to_db", {"file_path": path, "table": "sales", "batch_id": "batch_0001"},
                   ctx_from(state))
    assert res["error"]["type"] == "not_validated"

    val = run_tool("validate_data", {"file_path": path, "schema_name": "sales"}, ctx_from(state))
    state = apply_event(state, ToolResultMsg(tool_name="validate_data", result=val))
    state = apply_event(state, ValidationRecorded(record=record_from_validation(val["data"])))
    ctx = ctx_from(state)
    assert ctx.validations[path]["file_hash"] == val["data"]["file_hash"]
    assert ctx.user_id == "alice" and ctx.thread_id == "t1"

    res = run_tool("load_to_db", {"file_path": path, "table": "sales", "batch_id": "batch_0001"},
                   ctx)
    assert res["status"] == "ok" and res["data"]["rows_loaded"] == 20


def test_validation_recorded_replaces_older_record_for_same_file():
    rec = {"file_path": "work/a.csv", "schema_name": "sales", "file_hash": "h1",
           "total_rows": 10, "valid_rows": 5, "rejected_pct": 50.0}
    state = AgentState(thread_id="t1", user_id="alice")
    state = apply_event(state, ValidationRecorded(record=rec))
    state = apply_event(state, ValidationRecorded(record={**rec, "file_hash": "h2",
                                                          "valid_rows": 10,
                                                          "rejected_pct": 0.0}))
    assert len(state.validations) == 1 and state.validations[0].file_hash == "h2"


# ===========================================================================
# build_context
# ===========================================================================


def long_state(n=10):
    state = AgentState(thread_id="t1", user_id="alice")
    for i in range(1, n + 1):
        state = apply_event(state, UserMsg(content=f"message {i:02d} " + "x" * 40))
    return state


def test_build_context_full_and_last_n():
    state = long_state()
    full = build_context(state, ["a note"], strategy="full")
    assert full.message_count == 10 and full.dropped == 0 and full.notes == ()
    last = build_context(state, ["a note"], strategy="last_n", last_n=3)
    assert [m.content[:10] for m in last.messages] == ["message 08", "message 09", "message 10"]
    assert last.dropped == 7 and last.notes == ()
    both = build_context(state, ["a note"], strategy="notes_last_n", last_n=3)
    assert both.notes == ("a note",) and both.message_count == 3


def test_build_context_size_uses_ceil_chars_over_4():
    state = long_state(3)
    ctx = build_context(state, [], strategy="full")
    expected_chars = len(SYSTEM_PROMPT) + sum(len(m.content) for m in state.messages)
    assert ctx.chars == expected_chars
    assert ctx.est_tokens == math.ceil(expected_chars / 4)


def test_build_context_budget_keeps_newest_and_never_cuts_system_or_notes():
    state = long_state()
    note = "N" * 150
    tiny = build_context(state, [note], strategy="notes_last_n", last_n=10, budget_tokens=1,
                         query="final question?")
    assert tiny.system == SYSTEM_PROMPT and tiny.notes == (note,)   # kept in full
    assert [m.content for m in tiny.messages] == ["final question?"]  # query kept
    assert tiny.dropped == 10
    budget = build_context(state, [note], strategy="notes_last_n", last_n=10,
                           budget_tokens=estimate_budget(state, note, keep=4))
    assert [m.content[:10] for m in budget.messages] == [f"message {i:02d}" for i in range(7, 11)]


def estimate_budget(state, note, keep):
    chars = len(SYSTEM_PROMPT) + len(note) + sum(len(m.content) for m in state.messages[-keep:])
    return math.ceil(chars / 4)


def test_build_context_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        build_context(long_state(1), [], strategy="everything")


# ===========================================================================
# Comparison (MOCK model)
# ===========================================================================


def test_comparison_full_vs_reduced_context():
    rows = {r["strategy"]: r for r in run_comparison()}
    full, last, notes = rows["full"], rows["last_n (N=4)"], rows["notes_last_n (N=4)"]
    assert full["messages"] == 14 and full["correct"] and full["answer"] == EXPECTED_ANSWER
    assert last["messages"] == 4 and not last["fact_present"] and not last["correct"]
    assert last["answer"].startswith("UNKNOWN")           # asks instead of guessing
    assert notes["messages"] == 4 and notes["notes"] == 1 and notes["correct"]
    assert last["chars"] < notes["chars"] < full["chars"]
