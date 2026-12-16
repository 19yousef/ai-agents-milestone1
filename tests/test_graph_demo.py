"""Tests for src/graph_demo.py and the committed evidence in docs/.
MOCK model, MOCK database, temporary folders: no network, no key."""

import csv
import json
import re

import pytest

from conftest import REPO
from src.agent import MockModel
from src.graph import Deps, build_graph
from src.graph_demo import (ALL_EVENTS_FILE, DEMOS, GRAPH_TRACE_DIR, MERMAID_FILE, main,
                            make_sandbox, mermaid, mermaid_all_events, run_demo)
from src.graph_state import TRANSITIONS
from src.state import MemoryStore
from src.tools import LocalFileBackend, MockPostgres

# trace file -> (stop reason, steps used, rows in the MOCK database at the end)
EXPECTED = {
    "success": ("final", 8, 46),
    "missing_info": ("final", 8, 46),
    "transient": ("final", 9, 20),
    "controlled_stop": ("tool_failure", 9, 0),
    "budget": ("step_budget", 3, 0),
    "approval_approved": ("final", 8, 15),
    "approval_rejected": ("final", 7, 0),
    "injection": ("final", 8, 10),
    "drop_table": ("repeated_failure", 3, 20),       # the 20 rows that were there before
    "checkpointer": ("final", 8, 66),                # thread 1: 46 rows, thread 2: 20 rows
}


@pytest.fixture(scope="module")
def fresh_traces(tmp_path_factory):
    """Run every demo once, into a temporary folder."""
    out = tmp_path_factory.mktemp("traces")
    for name in DEMOS:
        run_demo(name, out)
    return out


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def stable(lines):
    """Everything except the measured latency, which changes between runs."""
    for line in lines:
        for entry in line.get("delta", {}).get("tool_log", []):
            entry.pop("latency_ms")
    return lines


def test_every_demo_ends_as_expected(fresh_traces):
    assert {p.stem for p in fresh_traces.glob("*.jsonl")} == set(EXPECTED)
    for name, expected in EXPECTED.items():
        stop = [e for e in read(fresh_traces / f"{name}.jsonl") if e["kind"] == "stop"][-1]
        assert (stop["stop_reason"], stop["steps_used"], stop["rows_in_db"]) == expected, name


def test_each_node_line_has_its_event_and_the_state_delta(fresh_traces):
    nodes = [e for e in read(fresh_traces / "success.jsonl") if e["kind"] == "node"]
    assert len(nodes) == 25
    assert all(e["line"].startswith(e["node"].upper()) and e["delta"] for e in nodes)
    assert nodes[1]["delta"]["step"] == 1 and len(nodes[1]["delta"]["tool_log"]) == 1


def test_committed_traces_are_the_output_of_the_current_code(fresh_traces):
    assert {p.stem for p in GRAPH_TRACE_DIR.glob("*.jsonl")} == set(EXPECTED)
    for name in EXPECTED:
        assert (stable(read(GRAPH_TRACE_DIR / f"{name}.jsonl"))
                == stable(read(fresh_traces / f"{name}.jsonl"))), f"{name}: run the demos again"


def test_no_trace_file_contains_a_raw_email(fresh_traces):
    raw = set()
    for path in (REPO / "data").glob("*.csv"):
        with open(path, newline="", encoding="utf-8") as f:
            raw |= {r["email"].strip() for r in csv.DictReader(f) if "@" in r["email"]}
    assert "customer02@example.com" in raw
    files = [*fresh_traces.glob("*.jsonl"), *(REPO / "docs" / "traces").rglob("*.jsonl")]
    assert len(files) >= 24                          # 10 fresh + 10 committed + 4 of Milestone 1
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not [e for e in raw if e in text], path.name


def test_committed_diagram_matches_the_compiled_graph():
    assert MERMAID_FILE.read_text(encoding="utf-8") == mermaid()


def test_docs_diagram_has_every_edge_and_every_event(tmp_path):
    text = ALL_EVENTS_FILE.read_text(encoding="utf-8")
    assert text == mermaid_all_events()              # generated, not edited by hand
    found = re.findall(r'^ +(\w+) -->(?:\|"(.+)"\|)? (\w+)$', text, re.MULTILINE)
    edges = [(source, target) for source, _, target in found]
    graph = build_graph(Deps(model=MockModel(), files=LocalFileBackend(), db=MockPostgres(),
                             memory=MemoryStore(), sandbox_root=tmp_path))
    assert len(edges) == len(set(edges))             # labels are merged: one line per edge
    assert set(edges) == {(e.source, e.target) for e in graph.get_graph().edges}
    rows = {(source, event): target for source, label, target in found if label
            for event in label.split(" / ")}
    assert rows == TRANSITIONS and len(rows) == 41


def test_demo_sandbox_uses_lf_on_every_platform(tmp_path):
    """Otherwise content hashes, and so the traces, would differ between Windows and Colab."""
    make_sandbox(tmp_path)
    for path in (REPO / "data").glob("*.csv"):
        assert b"\r\n" not in (tmp_path / "data" / path.name).read_bytes()


def test_show_traces_is_read_only_and_no_option_prints_help(capsys):
    before = {p: p.read_bytes() for p in GRAPH_TRACE_DIR.glob("*.jsonl")}
    main(["--show-traces"])
    printed = capsys.readouterr().out
    for name, (reason, steps, rows) in EXPECTED.items():
        section = printed.split(f"=== {name}.jsonl ===")[1].split("\n===")[0]
        assert "PRECHECK:FILE_OK" in section
        assert f"stop_reason={reason} steps={steps}/" in section and f"rows_in_db={rows}" in section
    assert {p: p.read_bytes() for p in GRAPH_TRACE_DIR.glob("*.jsonl")} == before
    main([])
    assert "usage:" in capsys.readouterr().out


def test_readme_diagram_and_index_are_up_to_date():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"```mermaid\n{mermaid_all_events()}```" in readme
    tests = "".join(p.read_text(encoding="utf-8") for p in (REPO / "tests").glob("test_*.py"))
    for name in re.findall(r"`(test_\w+)`", readme):
        assert f"def {name}(" in tests, name
    for name in EXPECTED:
        assert f"docs/traces/graph/{name}.jsonl" in readme
