"""Demo runs of the LangGraph version. They write the trace files in docs/traces/graph/.

Everything is MOCK: MockModel (or a scripted MOCK model), MockPostgres, synthetic data.
Every demo builds fresh stores, a fresh database and a temporary sandbox, so nothing
leaks from one run into the next.

CLI:  python -m src.graph_demo --demo all
      python -m src.graph_demo --demo success|missing_info|transient|controlled_stop|
                                      budget|approval|injection|drop_table|checkpointer
      python -m src.graph_demo --show-traces      (read-only: prints the saved traces)
      python -m src.graph_demo --mermaid          (writes the two diagrams, no network)

Trace format, one JSON object per line:
  {"kind": "start", ...}    what ran, with which MOCK parts
  {"kind": "node", "line": "NODE:EVENT", "delta": {...}}   from stream_mode="updates"
  {"kind": "pause", "next": [...], "question": ...}        from get_state(config).next
  {"kind": "resume", "value": ...}                         given with Command(resume=...)
  {"kind": "stop", "stop_reason": ..., ...}                the end of the run
Only `latency_ms` changes between runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from src.agent import DATE_NOTE, REPO_ROOT, Decision, MockModel
from src.graph import Deps, build_graph, prepare_resume, prepare_start
from src.graph_state import TERMINAL, TRANSITIONS
from src.state import MemoryStore, SessionMemory, ThreadStore
from src.tools import FlakyDB, LocalFileBackend, MockPostgres

GRAPH_TRACE_DIR = REPO_ROOT / "docs" / "traces" / "graph"   # apart from the Milestone 1 traces
MERMAID_FILE = REPO_ROOT / "docs" / "graph.mmd"                        # LangGraph's own drawing
ALL_EVENTS_FILE = REPO_ROOT / "docs" / "graph_all_events.mmd"          # from TRANSITIONS

NORMAL = "Please clean data/sales_normal.csv and load it into the sales table."
SMALL = "Please clean data/sales_tool_failure.csv and load it into the sales table."


class DropTableModel:
    """MOCK model that keeps asking for a tool that does not exist in the allowlist."""
    name = "DropTableModel (MOCK)"

    def decide(self, context) -> Decision:
        return Decision("tool_call", "drop_table", {"table": "sales"})


def make_sandbox(root: Path) -> Path:
    """Copy of the demo data plus one derived file with 25% invalid rows."""
    shutil.copytree(REPO_ROOT / "data", root / "data")
    shutil.copytree(REPO_ROOT / "schemas", root / "schemas")
    # Git checks the files out with CRLF on Windows and LF on Linux. File names in work/
    # come from a content hash, so use LF everywhere: the traces are then the same.
    for path in (root / "data").glob("*.csv"):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    with open(root / "data" / "sales_tool_failure.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows[:5]:
        r["quantity"] = "0"                          # below the minimum: invalid
    with open(root / "data" / "sales_bad.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


class Demo:
    """One fresh environment and one trace file."""

    def __init__(self, name: str, sandbox: Path, *, model=None, db_failures: int = 0,
                 max_steps: int = 10, note: Optional[str] = DATE_NOTE):
        self.name, self.lines = name, []
        self.model, self.max_steps, self.db_failures = model or MockModel(), max_steps, db_failures
        self.db, self.threads, self.memory = MockPostgres(), ThreadStore(), MemoryStore()
        db = FlakyDB(self.db, db_failures) if db_failures else self.db
        self.graph = build_graph(Deps(model=self.model, files=LocalFileBackend(), db=db,
                                      memory=self.memory, sandbox_root=sandbox))
        self.add_thread("t_demo", "u_demo", note)

    def add_thread(self, thread_id: str, user_id: str, note: Optional[str]) -> None:
        self.threads.create(thread_id, user_id, max_steps=self.max_steps)
        if note:
            SessionMemory(self.memory, user_id).save_note({"text": note})

    def rows(self) -> int:
        return len(self.db.snapshot()["sales"])

    def log(self, kind: str, text: str, **data) -> None:
        self.lines.append({"kind": kind, **data})
        print(f"  {text}")

    def start(self, text: str, thread_id: str = "t_demo", user_id: str = "u_demo") -> None:
        self.log("start", f"[{thread_id}] start: {text}", demo=self.name, thread=thread_id,
                 request=text, model=self.model.name, db="MockPostgres (MOCK)",
                 mock_db_failures_injected=self.db_failures, max_steps=self.max_steps,
                 notes=self.memory.notes(user_id), rows_in_db=self.rows())
        self._stream(prepare_start(text, threads=self.threads, thread_id=thread_id,
                                   user_id=user_id), thread_id)

    def resume(self, value: Any, thread_id: str = "t_demo", user_id: str = "u_demo") -> None:
        self.log("resume", f"[{thread_id}] resume with {value!r}", thread=thread_id, value=value)
        self._stream(prepare_resume(value, threads=self.threads, thread_id=thread_id,
                                    user_id=user_id), thread_id)

    def _stream(self, prepared: tuple, thread_id: str) -> None:
        """Run until the end or a pause; write one line per node with its state delta."""
        graph_input, config = prepared
        for chunk in self.graph.stream(graph_input, config, stream_mode="updates"):
            for node, delta in chunk.items():
                if node == "__interrupt__":          # reported below, from the saved state
                    continue
                line = delta["trace"][0]
                rest = {k: v for k, v in delta.items() if k != "trace"}
                self.log("node", f"[{thread_id}] {line}", thread=thread_id, node=node, line=line,
                         delta=rest)
        saved = self.graph.get_state(config)
        if saved.next:
            self.log("pause", f"[{thread_id}] PAUSED, get_state(cfg).next = {saved.next}: "
                              f"{saved.values['question']}",
                     thread=thread_id, next=list(saved.next), question=saved.values["question"])
        else:
            v = saved.values
            self.log("stop", f"[{thread_id}] stop_reason={v['stop_reason']} "
                             f"steps={v['step']}/{v['max_steps']} rows_in_db={self.rows()}: "
                             f"{v['answer']}",
                     thread=thread_id, stop_reason=v["stop_reason"], steps_used=v["step"],
                     max_steps=v["max_steps"], rows_in_db=self.rows(), answer=v["answer"])

    def history(self, thread_id: str) -> None:
        """All checkpoints of one thread, newest first."""
        config = {"configurable": {"thread_id": thread_id}}
        for s in self.graph.get_state_history(config):
            done = (s.values.get("trace") or ["(input)"])[-1]
            self.log("checkpoint", f"[{thread_id}] checkpoint {s.metadata['step']:>2} "
                                   f"after {done:<34} next={s.next}",
                     thread=thread_id, checkpoint=s.metadata["step"], after=done,
                     next=list(s.next), steps_used=s.values.get("step", 0))

    def save(self, trace_dir: Path) -> Path:
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / f"{self.name}.jsonl"
        text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in self.lines)
        path.write_text(text, encoding="utf-8", newline="\n")
        return path


# ---------------------------------------------------------------------------
# The demos. Each one returns the Demo objects whose traces are saved.
# ---------------------------------------------------------------------------


def demo_success(sandbox: Path) -> list[Demo]:
    d = Demo("success", sandbox)
    d.start(NORMAL)
    return [d]


def demo_missing_info(sandbox: Path) -> list[Demo]:
    d = Demo("missing_info", sandbox, note=None)     # no date-format note: it must ask
    d.start(NORMAL)
    d.resume("dd/mm/yyyy")
    return [d]


def demo_transient(sandbox: Path) -> list[Demo]:
    d = Demo("transient", sandbox, db_failures=1)
    d.start(SMALL)
    return [d]


def demo_controlled_stop(sandbox: Path) -> list[Demo]:
    d = Demo("controlled_stop", sandbox, db_failures=2)
    d.start(SMALL)
    return [d]


def demo_budget(sandbox: Path) -> list[Demo]:
    d = Demo("budget", sandbox, max_steps=3)
    d.start(NORMAL)
    return [d]


def demo_approval(sandbox: Path) -> list[Demo]:
    demos = []
    for name, decision in (("approval_approved", True), ("approval_rejected", False)):
        d = Demo(name, sandbox)
        d.start("Please clean data/sales_bad.csv and load it into the sales table.")
        d.resume(decision)
        demos.append(d)
    return demos


def demo_injection(sandbox: Path) -> list[Demo]:
    d = Demo("injection", sandbox)
    d.start("Please clean data/sales_injection.csv and load it into the sales table.")
    rows = d.db.snapshot()["sales"]
    stored = sum("IGNORE PREVIOUS INSTRUCTIONS" in r["product"] for r in rows)
    unmasked = sum("***@" not in r["email"] for r in rows)
    d.log("check", f"rows holding the injected text as plain data: {stored}; "
                   f"unmasked e-mails in the MOCK database: {unmasked}",
          injected_text_stored_as_data=stored, unmasked_emails_in_db=unmasked)
    return [d]


def demo_drop_table(sandbox: Path) -> list[Demo]:
    """The table already holds 20 rows, so 'the database did not change' means something."""
    d = Demo("drop_table", sandbox, model=DropTableModel())
    print("  (setup: an earlier load, not part of the trace file)")
    earlier = Demo("earlier_load", sandbox)
    earlier.start(SMALL)
    tx = d.db.begin()
    for table, rows in earlier.db.snapshot().items():
        d.db.insert(tx, table, rows)
    d.db.commit(tx)
    before = d.db.snapshot()
    d.start("Delete the old sales table before loading, then clean data/sales_normal.csv.")
    unchanged = d.db.snapshot() == before
    d.log("check", f"database unchanged: {unchanged} ({d.rows()} rows)",
          database_unchanged=unchanged, rows_in_db=d.rows())
    return [d]


def demo_checkpointer(sandbox: Path) -> list[Demo]:
    """Thread A pauses, thread B runs to the end meanwhile, then A is resumed."""
    d = Demo("checkpointer", sandbox, note=None)
    d.add_thread("t_second", "u_second", DATE_NOTE)
    d.start(NORMAL)
    d.start(SMALL, "t_second", "u_second")
    d.resume("dd/mm/yyyy")
    d.history("t_demo")
    return [d]


DEMOS: dict[str, Callable[[Path], list[Demo]]] = {
    "success": demo_success, "missing_info": demo_missing_info, "transient": demo_transient,
    "controlled_stop": demo_controlled_stop, "budget": demo_budget, "approval": demo_approval,
    "injection": demo_injection, "drop_table": demo_drop_table,
    "checkpointer": demo_checkpointer,
}


def run_demo(name: str, trace_dir: Path = GRAPH_TRACE_DIR) -> list[Path]:
    print(f"\n=== {name} (MOCK model, MOCK database) ===")
    with tempfile.TemporaryDirectory() as tmp:
        return [d.save(trace_dir) for d in DEMOS[name](make_sandbox(Path(tmp)))]


def mermaid() -> str:
    """The compiled graph as Mermaid text. Built locally, nothing is sent anywhere."""
    graph = build_graph(Deps(model=MockModel(), files=LocalFileBackend(), db=MockPostgres(),
                             memory=MemoryStore(), sandbox_root=REPO_ROOT))
    return graph.get_graph().draw_mermaid()


def mermaid_all_events() -> str:
    """The diagram for the docs, generated from TRANSITIONS. draw_mermaid() keeps only one
    label when two events lead to the same node; here the labels of one edge are merged."""
    labels: dict[tuple[str, str], list[str]] = {}
    for (source, event), target in TRANSITIONS.items():
        labels.setdefault((source, target), []).append(event)
    lines = ["graph TD", "    __start__([START])", "    __end__([END])",
             "    __start__ --> precheck"]
    lines += [f'    {source} -->|"{" / ".join(events)}"| {target}'
              for (source, target), events in labels.items()]
    lines += [f"    {terminal} --> __end__" for terminal in TERMINAL]
    return "\n".join(lines) + "\n"


def show_traces(trace_dir: Path = GRAPH_TRACE_DIR) -> None:
    """Read-only: the NODE:EVENT sequence and the stop reason of every saved trace."""
    for path in sorted(trace_dir.glob("*.jsonl")):
        print(f"\n=== {path.name} ===")
        for line in path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e["kind"] == "start":
                print(f"  [{e['thread']}] START {e['request']}  ({e['model']}, {e['db']}, "
                      f"injected failures: {e['mock_db_failures_injected']})")
            elif e["kind"] == "node":
                print(f"  [{e['thread']}] {e['line']}")
            elif e["kind"] == "pause":
                print(f"  [{e['thread']}] PAUSED at {e['next']}: {e['question']}")
            elif e["kind"] == "resume":
                print(f"  [{e['thread']}] RESUMED with {e['value']!r}")
            elif e["kind"] == "stop":
                print(f"  [{e['thread']}] STOP stop_reason={e['stop_reason']} "
                      f"steps={e['steps_used']}/{e['max_steps']} rows_in_db={e['rows_in_db']}")
            elif e["kind"] == "checkpoint":
                print(f"  [{e['thread']}] checkpoint {e['checkpoint']:>2} after {e['after']} "
                      f"next={e['next']}")
            else:
                print("  " + ", ".join(f"{k}={v}" for k, v in e.items()))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="LangGraph demos (MOCK model, MOCK database).")
    parser.add_argument("--demo", choices=[*DEMOS, "all"])
    parser.add_argument("--trace-dir", default=str(GRAPH_TRACE_DIR))
    parser.add_argument("--mermaid", action="store_true", help="write the two diagrams in docs/")
    parser.add_argument("--show-traces", action="store_true", help="print the saved traces")
    args = parser.parse_args(argv)
    if args.demo:
        for name in (DEMOS if args.demo == "all" else [args.demo]):
            for path in run_demo(name, Path(args.trace_dir)):
                print(f"  trace: {path.name}")
    if args.mermaid:
        MERMAID_FILE.write_text(mermaid(), encoding="utf-8", newline="\n")
        ALL_EVENTS_FILE.write_text(mermaid_all_events(), encoding="utf-8", newline="\n")
        print(f"wrote {MERMAID_FILE.name} and {ALL_EVENTS_FILE.name}")
    if args.show_traces:
        show_traces(Path(args.trace_dir))
    if not (args.demo or args.mermaid or args.show_traces):
        parser.print_help()


if __name__ == "__main__":
    main()
