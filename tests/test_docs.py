"""Tests behind the Milestone 2 documents. MOCK model, MOCK database, no network, no key."""

import csv
import re

from conftest import REPO
from src.graph_demo import ALL_EVENTS_FILE
from test_graph import NORMAL, make_env, question, snapshot, start


def test_overview_diagram_uses_only_real_nodes(sandbox):
    """docs/graph_overview.mmd is written by hand, so check its names against the real graph."""
    text = (REPO / "docs" / "graph_overview.mmd").read_text(encoding="utf-8")
    names = {name for edge in re.findall(r'^ +(\w+) -->(?:\|"[^"]+"\|)? (\w+)$', text, re.M)
             for name in edge} | set(re.findall(r"^ +(\w+)\[\[", text, re.M))
    nodes = set(make_env(sandbox).graph.get_graph().nodes) - {"__start__", "__end__"}
    assert names - {"any_step"} == nodes and len(nodes) == 14    # any_step: a drawn group
    # The copies inside the document are the same text as the two files.
    document = (REPO / "docs" / "milestone2.md").read_text(encoding="utf-8")
    for diagram in (text, ALL_EVENTS_FILE.read_text(encoding="utf-8")):
        assert f"```mermaid\n{diagram}```" in document


def test_proposal_case_1_and_amt_question_of_case_3(sandbox):
    """Case 1 with the proposal's own numbers. Case 3 ("clean and load" without a target
    table, unclear column 'amt') only PARTLY: the agent asks about 'amt', but it does not
    notice that no table was named. The input files are derived from the demo data."""
    def read(name):
        with open(sandbox / "data" / name, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def write(rows):
        with open(sandbox / "data" / "case.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Case 1: 480 rows, 12 of them duplicates, dates dd/mm/yyyy -> 468 loaded and verified.
    base = read("sales_tool_failure.csv")                     # 20 valid rows
    unique = [{**base[i % 20], "transaction_id": f"T{i:04d}"} for i in range(468)]
    assert all(re.fullmatch(r"\d\d/\d\d/\d{4}", r["date"]) for r in unique)
    write(unique + unique[:12])
    env = make_env(sandbox)
    out = start(env, NORMAL.replace("sales_normal", "case"))
    rows = env.db.snapshot()["sales"]
    assert out["stop_reason"] == "final" and len(rows) == 468
    assert ("480 rows read, 12 duplicates removed, 0 invalid rows found, 468 loaded, "
            "468 verified") in out["answer"]
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\d", r["date"]) and "***@" in r["email"] for r in rows)

    # Case 3: the proposal's own words plus the file path, and no table. customer_id exists,
    # so 'amt' is the only unclear column -> one question about it, and nothing is loaded.
    write([{"customer_id": "C002", **r} for r in read("sales_missing_info.csv")])
    env = make_env(sandbox)
    out = start(env, "תנקה ותטען data/case.csv")
    asked = question(out)
    assert "'amt' is ambiguous (unit_price or total_amount?)" in asked
    assert "customer_id" not in asked and out["questions_asked"] == 1
    assert "table" not in asked                               # known gap: not asked about
    assert snapshot(env).next == ("ask_user",)
    assert [e["tool"] for e in out["tool_log"]] == ["profile_file"]   # nothing was transformed
    assert env.db.snapshot() == {"sales": [], "load_log": []}
