"""Agent loop for the sales-CSV cleaning agent (Milestone 1).

    decide -> validate + execute (run_tool) -> observe (apply_event) -> decide again, or stop

The model only REQUESTS a tool call (a Decision). The code decides: run_tool
checks the allowlist, the arguments and the permissions, and applies timeout and
retries. All state changes go through apply_event.

Stop conditions:
  final            the model gives a final answer
  clarify          the model needs the user (approval_required, missing customer_id,
                   ambiguous amt, missing date-format note)
  tool_failure     a tool failed and the model stops (e.g. DB still down after the retry)
  repeated_failure the same tool failed twice in a row
  step_budget      the step budget of this run is used up
The step budget does not replace the per-call timeout inside run_tool.

Models:
  MockModel     deterministic if-logic, no LLM, no key (the default; used in tests)
  GeminiAdapter optional real model, used only if GEMINI_API_KEY is set (UNTESTED)
Swapping the model changes nothing in validation, execution or stop logic.

CLI:  python -m src.agent --demo clean|tool_failure|controlled_stop|missing_info|all
      python -m src.agent --show-traces
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Protocol

from src.state import (AgentState, AssistantMsg, ContextPacket, MemoryStore, SessionMemory,
                       Stop, ThreadStore, ToolResultMsg, UserMsg, ValidationRecorded,
                       apply_event, build_context, build_tool_context)
from src.tools import (DBBackend, FileBackend, FlakyDB, LocalFileBackend, MockPostgres,
                       contracts, record_from_validation, run_tool)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACE_DIR = REPO_ROOT / "docs" / "traces"
CONTEXT_LAST_N = 4  # the model sees the user's notes + the newest 4 messages

# Date formats the MOCK model recognises in a note -> strptime format.
DATE_FORMATS = {"dd/mm/yyyy": "%d/%m/%Y", "mm/dd/yyyy": "%m/%d/%Y",
                "yyyy-mm-dd": "%Y-%m-%d", "dd.mm.yyyy": "%d.%m.%Y"}


def date_format_from_text(text: str) -> Optional[str]:
    text = text.lower()
    for spoken, fmt in DATE_FORMATS.items():
        if spoken in text:
            return fmt
    return None


# ---------------------------------------------------------------------------
# Decisions and model adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    kind: Literal["tool_call", "final", "clarify", "fail"]
    tool: Optional[str] = None
    args: Optional[dict] = None
    text: str = ""


class ModelAdapter(Protocol):
    name: str

    def decide(self, context: ContextPacket) -> Decision: ...


def _last_tool_result(context: ContextPacket) -> Optional[tuple[str, dict]]:
    """Newest tool result in the context, as (tool_name, result envelope)."""
    for m in reversed(context.messages):
        if m.role == "tool":
            try:
                return m.tool_name, json.loads(m.content)
            except json.JSONDecodeError:
                return m.tool_name, {"status": "error", "error": {"type": "unreadable"}}
    return None


# The fixed cleaning plan of the MOCK model: (operation, params).
CLEANING_PLAN = [
    ("strip_whitespace", {"column": "customer_id"}),
    ("strip_whitespace", {"column": "product"}),
    ("drop_duplicates", {}),
    ("cast_type", {"column": "date", "to": "date"}),   # source_format comes from the notes
    ("mask_pii", {"column": "email", "kind": "email"}),
]


class MockModel:
    """MOCK model: plain if-logic over what it receives (no LLM, no key).

    It sees only the ContextPacket (system prompt, the user's notes, the newest
    messages), exactly like a real model would. Cell values inside tool results
    are never treated as instructions: it only reads fixed fields
    (columns, output_path, operation, params, file_hash, error.type)."""

    name = "MockModel (MOCK)"

    def decide(self, context: ContextPacket) -> Decision:
        last = _last_tool_result(context)
        if last is None:
            return self._start(context)
        tool, result = last
        if result.get("status") != "ok":
            return self._on_error(tool, result.get("error", {}))
        data = result["data"]
        if tool == "profile_file":
            return self._after_profile(data)
        if tool == "apply_transform":
            return self._after_transform(data, context)
        if tool == "validate_data":
            return Decision("tool_call", "load_to_db", {
                "file_path": data["file_path"], "table": "sales",
                # Deterministic idempotency key: the same file content -> the same batch_id.
                "batch_id": f"b_{data['file_hash'][:16]}"})
        if tool == "load_to_db":
            return Decision("final", text=(
                f"Loaded {data['rows_loaded']} rows into {data['table']} "
                f"(batch {data['batch_id']}), verified {data['rows_verified']}; "
                f"skipped {data['rows_skipped_invalid']} invalid rows."))
        return Decision("fail", text=f"unexpected tool result from {tool}")

    def _start(self, context: ContextPacket) -> Decision:
        users = [m.content for m in context.messages if m.role == "user"]
        match = re.search(r"data/[A-Za-z0-9_./-]+\.csv", users[-1] if users else "")
        if not match:
            return Decision("clarify", text="Which CSV file in data/ should I clean?")
        return Decision("tool_call", "profile_file", {"file_path": match.group(0)})

    def _after_profile(self, data: dict) -> Decision:
        columns = [c["name"] for c in data["columns"]]
        problems = []
        if "customer_id" not in columns:
            problems.append("the file has no customer_id column")
        if "amt" in columns and not {"unit_price", "total_amount"} <= set(columns):
            problems.append("the column 'amt' is ambiguous (unit_price or total_amount?)")
        if problems:
            return Decision("clarify", text="I need your help before cleaning: "
                            + "; ".join(problems) + ".")
        op, params = CLEANING_PLAN[0]
        return Decision("tool_call", "apply_transform",
                        {"input_path": data["file_path"], "operation": op, "params": params})

    def _after_transform(self, data: dict, context: ContextPacket) -> Decision:
        done = (data["operation"], data["params"].get("column"))
        keys = [(op, p.get("column")) for op, p in CLEANING_PLAN]
        index = keys.index(done) + 1 if done in keys else len(keys)
        if index >= len(CLEANING_PLAN):
            return Decision("tool_call", "validate_data",
                            {"file_path": data["output_path"], "schema_name": "sales"})
        op, params = CLEANING_PLAN[index]
        if op == "cast_type":
            fmt = date_format_from_text(" ".join(context.notes))
            if fmt is None:
                return Decision("clarify", text=(
                    "What is the format of the date column (for example dd/mm/yyyy)? "
                    "I will save it as a note for next time."))
            params = {**params, "source_format": fmt}
        return Decision("tool_call", "apply_transform",
                        {"input_path": data["output_path"], "operation": op, "params": params})

    def _on_error(self, tool: str, error: dict) -> Decision:
        etype = error.get("type", "unknown")
        if etype == "approval_required":
            reason = error.get("details", {}).get("reason", "")
            return Decision("clarify", text=f"{tool} needs your approval ({reason}): "
                            f"{error.get('message', '')}")
        # Never retry here: run_tool already used the retry budget (lecture 2).
        return Decision("fail", text=f"{tool} failed with {etype}: {error.get('message', '')} "
                        "Nothing more was done; please try again later.")


class GeminiAdapter:
    """Optional real model (google-genai). UNTESTED unless run with a real key.

    It gets the same context and the tool contracts, and must answer with a JSON
    Decision. Its output is only a request: run_tool still validates everything."""

    name = "GeminiAdapter (real model)"

    def __init__(self, api_key: str, model: Optional[str] = None):
        from google import genai  # lazy import: not needed for tests or the MOCK demo
        self._client = genai.Client(api_key=api_key)
        self._model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    def decide(self, context: ContextPacket) -> Decision:
        prompt = "\n\n".join([
            context.system,
            "User notes:\n" + "\n".join(context.notes) if context.notes else "User notes: none",
            "Tools:\n" + json.dumps(contracts()),
            "Conversation:\n" + "\n".join(f"[{m.role}{':' + m.tool_name if m.tool_name else ''}] "
                                          f"{m.content}" for m in context.messages),
            'Reply with ONE JSON object only: {"kind": "tool_call"|"final"|"clarify"|"fail", '
            '"tool": str|null, "args": object|null, "text": str}',
        ])
        try:
            reply = self._client.models.generate_content(model=self._model, contents=prompt)
            raw = (reply.text or "").strip().removeprefix("```json").removesuffix("```")
            d = json.loads(raw)
            return Decision(d["kind"], d.get("tool"), d.get("args"), d.get("text", ""))
        except Exception:
            return Decision("clarify", text="The model reply could not be used; please rephrase.")


def make_model(choice: str = "mock") -> ModelAdapter:
    """mock (default) | gemini (needs GEMINI_API_KEY) | auto (gemini if a key is set)."""
    key = os.environ.get("GEMINI_API_KEY")
    if choice == "gemini" and not key:
        raise SystemExit("GEMINI_API_KEY is not set; use --model mock")
    if choice == "gemini" or (choice == "auto" and key):
        return GeminiAdapter(key)
    return MockModel()


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    state: AgentState
    stop_reason: str
    final_text: str
    trace: list = field(default_factory=list)


def run_turn(user_message: str, *, model: ModelAdapter, threads: ThreadStore,
             memory: MemoryStore, thread_id: str, user_id: str, sandbox_root: Path,
             files: FileBackend, db: DBBackend, sleep=time.sleep,
             rng: Optional[random.Random] = None) -> RunResult:
    """Run one user turn until a stop condition. user_id/thread_id come from the session."""
    rng = rng or random.Random(0)
    state = apply_event(threads.get(thread_id, user_id), UserMsg(content=user_message))
    notes = SessionMemory(memory, user_id)
    trace: list = []
    last_failed_tool, stop_reason, final_text = None, "", ""

    # Safety cap on iterations; the real limit is the step budget in apply_event.
    for _ in range(state.max_steps + 2):
        context = build_context(state, notes.list_notes(), strategy="notes_last_n",
                                last_n=CONTEXT_LAST_N)
        decision = model.decide(context)

        if decision.kind in ("final", "clarify", "fail"):
            status = {"final": "final", "clarify": "clarify", "fail": "failed"}[decision.kind]
            final_text = decision.text
            state = apply_event(state, AssistantMsg(content=decision.text or status))
            state = apply_event(state, Stop(status=status, reason=decision.text[:300]))
            stop_reason = {"final": "final", "clarify": "clarify",
                           "failed": "tool_failure"}[status]
            break

        if state.status == "budget_exhausted":
            stop_reason = "step_budget"
            final_text = f"Stopped: the step budget ({state.max_steps}) is used up."
            break

        # Validate + execute. The ToolContext is rebuilt from the state before EACH call.
        tool_ctx = build_tool_context(state, sandbox_root=sandbox_root, files=files, db=db,
                                      sleep=sleep, rng=rng)
        result = run_tool(decision.tool or "", decision.args or {}, tool_ctx,
                          step=state.step + 1, trace=trace)
        state = apply_event(state, ToolResultMsg(tool_name=(decision.tool or "?")[:40],
                                                 result=result))
        if decision.tool == "validate_data" and result["status"] == "ok":
            record = record_from_validation(result["data"])
            state = apply_event(state, ValidationRecorded(record=record))

        if result["status"] == "error":
            if decision.tool == last_failed_tool:
                final_text = f"Stopped: {decision.tool} failed twice in a row."
                state = apply_event(state, Stop(status="failed", reason=final_text))
                stop_reason = "repeated_failure"
                break
            last_failed_tool = decision.tool
        else:
            last_failed_tool = None
    else:
        stop_reason = "step_budget"
        final_text = "Stopped: iteration limit reached."

    threads.save(state, user_id)
    trace.append({"event": "stop", "status": state.status, "reason": stop_reason,
                  "steps_used": state.step, "max_steps": state.max_steps,
                  "message": final_text, "model": model.name})
    return RunResult(state=state, stop_reason=stop_reason, final_text=final_text, trace=trace)


# ---------------------------------------------------------------------------
# Demos (all MOCK database; demo data only)
# ---------------------------------------------------------------------------

DATE_NOTE = "Sales files: date column is dd/mm/yyyy; amt means total_amount."

# name -> (input file, MOCK db_connection_error failures to inject, trace file)
DEMOS = {
    "clean": ("data/sales_normal.csv", 0, "clean_run.jsonl"),
    "tool_failure": ("data/sales_tool_failure.csv", 1, "transient_failure_run.jsonl"),
    "controlled_stop": ("data/sales_tool_failure.csv", 2, "controlled_stop_run.jsonl"),
    "missing_info": ("data/sales_missing_info.csv", 0, "missing_info_run.jsonl"),
}


@dataclass
class DemoResult:
    run: RunResult
    db: MockPostgres


def run_demo(name: str, sandbox_root: Path = REPO_ROOT, trace_dir: Optional[Path] = TRACE_DIR,
             model: Optional[ModelAdapter] = None, sleep=time.sleep,
             save_note: bool = True) -> DemoResult:
    file_path, failures, trace_file = DEMOS[name]
    user_id, thread_id = "u_demo", f"t_{name}"
    threads, memory = ThreadStore(), MemoryStore()
    threads.create(thread_id, user_id)
    if save_note:
        SessionMemory(memory, user_id).save_note({"text": DATE_NOTE})
    db = MockPostgres()                                   # fresh MOCK DB per demo
    backend: DBBackend = FlakyDB(db, fail_times=failures) if failures else db
    run = run_turn(f"Please clean {file_path} and load it into the sales table.",
                   model=model or MockModel(), threads=threads, memory=memory,
                   thread_id=thread_id, user_id=user_id, sandbox_root=sandbox_root,
                   files=LocalFileBackend(), db=backend, sleep=sleep,
                   rng=random.Random(7))                 # seeded jitter
    run.trace[-1]["demo"] = name
    run.trace[-1]["mock_db_failures_injected"] = failures
    run.trace[-1]["rows_in_db"] = len(db.snapshot()["sales"])
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        with open(trace_dir / trace_file, "w", encoding="utf-8") as f:
            for entry in run.trace:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return DemoResult(run=run, db=db)


def show_traces(trace_dir: Path = TRACE_DIR) -> None:
    for path in sorted(trace_dir.glob("*.jsonl")):
        print(f"=== {path.name} ===")
        for line in path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("event") == "stop":
                print(f"  STOP status={e['status']} reason={e['reason']} "
                      f"steps={e['steps_used']}/{e['max_steps']} rows_in_db={e.get('rows_in_db')}")
                print(f"       {e['message']}")
            else:
                args = e["args"] if isinstance(e["args"], dict) else {}
                what = args.get("operation", "")
                if isinstance(args.get("params"), dict) and args["params"].get("column"):
                    what += f"({args['params']['column']})"
                print(f"  step {e['step']:>2} {e['tool']:<16} {what:<28} {e['decision']:<9} "
                      f"attempts={e['attempts']} status={e['status']}"
                      + (f" error={e['error_type']}" if e["error_type"] else ""))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Sales-CSV cleaning agent demos (MOCK DB).")
    parser.add_argument("--demo", choices=[*DEMOS, "all"])
    parser.add_argument("--model", choices=["mock", "gemini", "auto"], default="mock")
    parser.add_argument("--trace-dir", default=str(TRACE_DIR))
    parser.add_argument("--show-traces", action="store_true")
    args = parser.parse_args(argv)
    trace_dir = Path(args.trace_dir)
    if args.demo:
        model = make_model(args.model)
        for name in (DEMOS if args.demo == "all" else [args.demo]):
            result = run_demo(name, trace_dir=trace_dir, model=model)
            print(f"[{name}] model={model.name} stop={result.run.stop_reason} "
                  f"rows_in_db={len(result.db.snapshot()['sales'])}: {result.run.final_text}")
    if args.show_traces:
        show_traces(trace_dir)
    if not args.demo and not args.show_traces:
        parser.print_help()


if __name__ == "__main__":
    main()
