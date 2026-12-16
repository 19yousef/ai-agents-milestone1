# AI Agents, Milestone 2: sales-file (CSV and Parquet) cleaning agent as a LangGraph graph

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/19yousef/ai-agents-milestone1/blob/main/notebook.ipynb)

Submitted by Yousef Ishan (solo submission).

Documents (in Hebrew): [Milestone 2 document](docs/milestone2.md), [one-page progress report](docs/progress_report.md) ([PDF](docs/progress_report.pdf)), [AI usage appendix](docs/ai_usage.md).

The agent takes a messy sales file (CSV or Parquet), profiles it, cleans it step by step, validates it and loads it into a database. Milestone 2 runs the same logic as Milestone 1 as a LangGraph `StateGraph`: conditional edges, a model-tools loop, a step budget, pauses with `interrupt()`, and a checkpointer that keeps every thread separate.

The model only **requests** an action; the code **decides**. The plain Python loop of Milestone 1, `src/agent.py`, is kept as the **lesson-4 baseline** for comparison. Its description is in the second half of this file.

## Run in Colab

Click the badge above and choose Run all. The notebook clones this repo, installs `requirements.txt`, runs `pytest`, all graph demos, prints the traces, and runs the Milestone 1 baseline in its last section. No key is needed.

## Run locally

Use Python 3.13 (the version used for the Milestone 2 runs).

```bash
git clone https://github.com/19yousef/ai-agents-milestone1
cd ai-agents-milestone1
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
pytest                                     # all tests, Milestone 1 and 2
python -m src.graph_demo --demo all        # runs every route, writes docs/traces/graph/*.jsonl
python -m src.graph_demo --show-traces     # prints the saved traces (read-only)
python -m src.graph_demo --demo checkpointer
python -m src.graph_demo --mermaid         # writes the two diagrams in docs/
```

`requirements.txt` pins the direct dependencies exactly: `langgraph==1.2.25`, `pyarrow==25.0.1`, `pydantic==2.14.2`, `pytest==8.4.2`, `typing_extensions==4.16.0`.

## The graph

Generated from the `TRANSITIONS` table in `src/graph_state.py` (41 rows). Events that lead from one node to the same next node share an arrow. Tests check that the table, the path maps, the compiled graph and this diagram agree.

```mermaid
graph TD
    __start__([START])
    __end__([END])
    __start__ --> precheck
    precheck -->|"FILE_OK"| profile_file
    precheck -->|"FILE_MISSING"| ask_user
    precheck -->|"FILE_REJECTED"| failed
    precheck -->|"CLARIFY_LIMIT"| stopped_clarify
    decide -->|"TOOL_REQUESTED"| check_request
    decide -->|"FINAL"| report
    decide -->|"CLARIFY"| ask_user
    decide -->|"CLARIFY_LIMIT"| stopped_clarify
    decide -->|"MODEL_FAILED"| failed
    check_request -->|"RUN_PROFILE"| profile_file
    check_request -->|"RUN_TRANSFORM"| apply_transform
    check_request -->|"RUN_VALIDATE"| validate_data
    check_request -->|"RUN_LOAD"| load_to_db
    check_request -->|"NEEDS_APPROVAL"| await_approval
    check_request -->|"REQUEST_REJECTED"| decide
    check_request -->|"REPEATED_FAILURE"| stopped_repeat
    check_request -->|"BUDGET_EXHAUSTED"| stopped_budget
    ask_user -->|"FILE_REPLIED"| precheck
    ask_user -->|"USER_REPLIED"| decide
    await_approval -->|"APPROVED"| load_to_db
    await_approval -->|"REJECTED"| report
    profile_file -->|"STEP_OK / STEP_FAILED"| decide
    profile_file -->|"STEP_RETRY"| profile_file
    profile_file -->|"REPEATED_FAILURE"| stopped_repeat
    profile_file -->|"BUDGET_EXHAUSTED"| stopped_budget
    apply_transform -->|"STEP_OK / STEP_FAILED"| decide
    apply_transform -->|"STEP_RETRY"| apply_transform
    apply_transform -->|"REPEATED_FAILURE"| stopped_repeat
    apply_transform -->|"BUDGET_EXHAUSTED"| stopped_budget
    validate_data -->|"STEP_OK / STEP_FAILED"| decide
    validate_data -->|"STEP_RETRY"| validate_data
    validate_data -->|"REPEATED_FAILURE"| stopped_repeat
    validate_data -->|"BUDGET_EXHAUSTED"| stopped_budget
    load_to_db -->|"STEP_OK / STEP_FAILED"| decide
    load_to_db -->|"STEP_RETRY"| load_to_db
    load_to_db -->|"REPEATED_FAILURE"| stopped_repeat
    load_to_db -->|"BUDGET_EXHAUSTED"| stopped_budget
    report --> __end__
    failed --> __end__
    stopped_repeat --> __end__
    stopped_budget --> __end__
    stopped_clarify --> __end__
```

LangGraph's own drawing is in `docs/graph.mmd`. It keeps only one label per arrow, so it hides `STEP_OK` on the four arrows from a tool to `decide`.

## What is MOCK

- **Model:** `MockModel` is deterministic if-logic, no LLM and no key. The drop-table demo uses a small scripted MOCK model.
- **Database:** `MockPostgres` is an in-memory stand-in with insert and select only. There is no real PostgreSQL adapter yet.
- **Failures:** the database errors in the transient and controlled-stop demos are injected by `FlakyDB`.
- **Data:** synthetic CSV files, and one Parquet copy, with fake `@example.com` addresses.
- **Real model:** `GeminiAdapter` is optional and **untested**; it has never been run with a real key.

Input files may be CSV or Parquet. Parquet columns must be text, numbers or dates, with at most 5,000 rows; every file the agent writes is CSV. `data/sales_normal.parquet` holds the same rows as `data/sales_normal.csv`. The Milestone 1 loop accepts CSV only.

## Routes, traces and tests

Every trace comes from a real run with the MOCK parts above. Each line holds the `NODE:EVENT` and the state change of one node. Only `latency_ms` changes between runs.

| Route | Result | Trace file | Test |
|---|---|---|---|
| (a) Success | `final`, 8 steps, 46 rows | `docs/traces/graph/success.jsonl` | `test_route_a_success` |
| (b) Missing date format: pause, then resume | `final`, 8 steps, 46 rows | `docs/traces/graph/missing_info.jsonl` | `test_route_b_missing_date_format_pauses_and_resumes` |
| (c1) One DB failure, then success | `final`, 9 steps, 20 rows | `docs/traces/graph/transient.jsonl` | `test_route_c1_one_db_failure_is_retried_then_succeeds` |
| (c2) Two DB failures | `tool_failure`, 9 steps, 0 rows | `docs/traces/graph/controlled_stop.jsonl` | `test_route_c2_two_db_failures_end_in_a_controlled_stop` |
| (d) Step budget of 3 | `step_budget`, 3 steps, 0 rows | `docs/traces/graph/budget.jsonl` | `test_route_d_step_budget_stops_the_run` |
| Over 10% rejected, approved | `final`, 8 steps, 15 rows | `docs/traces/graph/approval_approved.jsonl` | `test_approval_given_loads_the_valid_rows` |
| Over 10% rejected, not approved | `final`, 7 steps, 0 rows | `docs/traces/graph/approval_rejected.jsonl` | `test_anything_but_true_never_loads` |
| Prompt injection in a cell | `final`, 8 steps, 10 rows | `docs/traces/graph/injection.jsonl` | `test_injection_text_in_a_cell_changes_nothing` |
| Forbidden operation (drop table) | `repeated_failure`, 3 steps, table unchanged | `docs/traces/graph/drop_table.jsonl` | `test_drop_table_is_blocked_and_the_database_does_not_change` |
| Checkpointer: two threads, pause and resume | both `final`, 46 + 20 rows | `docs/traces/graph/checkpointer.jsonl` | `test_two_threads_do_not_mix` |

## Layout

```
src/graph_state.py      State (TypedDict with reducers), adapters, TRANSITIONS table
src/graph.py            the nodes, path maps, build_graph, start_run / resume_run
src/graph_demo.py       demo CLI: traces, trace viewer, diagrams
src/tools.py            the four tools, run_tool, MockPostgres (Milestone 1, reused)
src/state.py            AgentState, ThreadStore, SessionMemory, build_context (reused)
src/agent.py            lesson-4 baseline: the plain loop; also holds MockModel (reused)
tests/test_graph.py, tests/test_graph_demo.py    Milestone 2 tests
tests/test_parquet.py   Parquet input: the full route, typed columns, bad files
tests/test_docs.py      tests behind the documents (overview diagram, proposal cases 1 and 3)
docs/milestone2.md      the Milestone 2 document
docs/progress_report.md, docs/progress_report.pdf    one-page progress report
docs/traces/graph/      Milestone 2 traces
docs/graph_all_events.mmd, docs/graph.mmd        the full diagrams
docs/graph_overview.mmd  simplified overview, written by hand
notebook.ipynb          the single notebook, only runs the code
```

---

# Milestone 1 (lesson-4 baseline): tools + state/memory

An agent that takes a messy sales-transactions CSV and does the following:
1. Profiles it.
2. Cleans it step by step on intermediate copies.
3. Validates it against a target schema.
4. Loads it into a database with a row-count check.

The model only **requests** tool calls; the code **decides**. Every call is checked (allowlist, input validation, permissions), runs with a per-call timeout, and retries only failures that are temporary and safe to retry. The result is structured JSON.

## Tools (from the approved proposal)

| Tool | Kind | What it does |
|---|---|---|
| `profile_file` | read-only | columns, inferred types, % missing, duplicate rows, sample |
| `apply_transform` | compute, writes a new file in `work/` | one allowlisted operation: rename_column, cast_type, drop_duplicates, fill_missing, drop_missing, strip_whitespace, mask_pii |
| `validate_data` | read-only | checks the file against `schemas/sales.json` (types, ISO dates, masked e-mails only, unique keys) |
| `load_to_db` | **side effect** | loads the valid rows in one transaction, re-counts them, writes a `load_log` row (batch_id + file sha256). Needs human approval if more than 10% of rows were rejected or the columns differ from the table. At most 2 attempts, only on a DB connection error; a timeout is never retried. |

Each tool's full contract (description, input schema, output schema) is returned by `contract(name)` in `src/tools.py`.

## What is MOCK in Milestone 1

- **Model:** `MockModel` is deterministic if-logic with no LLM and no key. It is the default everywhere.
- **Database:** `MockPostgres` is an in-memory stand-in behind the `DBBackend` interface. It allows only insert and select. There is no PostgreSQL code in this milestone.
- **Failures:** `FlakyDB` / `FlakyFileBackend` inject temporary errors for the tool-failure demos and tests.
- **Data:** everything in `data/` is synthetic demo data (fake ids, `@example.com` e-mails).
- **Optional real model:** `GeminiAdapter` is used only if `GEMINI_API_KEY` is set. It is **untested**: it has not been run with a real key.

There are no passwords, API keys or personal data in this repository.

## Milestone 1 in Colab

The last section of the notebook, "lesson-4 baseline, Milestone 1", runs the context comparison and the four demos below. A real model runs only if a `GEMINI_API_KEY` secret exists in Colab Secrets.

## Milestone 1 commands

Install as described at the top of this file, then:

```bash
python -m src.compare_context          # writes docs/comparison_results.md
python -m src.agent --demo all         # writes docs/traces/*.jsonl
python -m src.agent --show-traces
```

`google-genai` is optional, unpinned and commented out in `requirements.txt`; it is only needed for the untested real-model adapter.

## Demos and traces

`python -m src.agent --demo <name>` runs the MOCK model with a fresh MockPostgres and a seeded RNG. It writes one JSONL line per tool call (`step, tool, args, decision, attempts, status, error_type, latency_ms`) plus a final stop line.

| Demo | Input | Ends with | Trace |
|---|---|---|---|
| `clean` | `data/sales_normal.csv` | final: 46 rows loaded, 2 invalid rows skipped | `docs/traces/clean_run.jsonl` |
| `tool_failure` | `data/sales_tool_failure.csv` + 1 MOCK DB error | final: load succeeds on attempt 2 | `docs/traces/transient_failure_run.jsonl` |
| `controlled_stop` | `data/sales_tool_failure.csv` + 2 MOCK DB errors | stop `tool_failure` (db_connection_error), nothing loaded | `docs/traces/controlled_stop_run.jsonl` |
| `missing_info` | `data/sales_missing_info.csv` | clarify: no customer_id, ambiguous `amt` | `docs/traces/missing_info_run.jsonl` |

`latency_ms` changes between runs; everything else is the same.

## Milestone 1 layout

```
src/tools.py            tool contracts, check(), run_tool(), DBBackend + MockPostgres
src/state.py            AgentState, apply_event, ThreadStore, SessionMemory, build_context
src/agent.py            agent loop, MockModel, optional GeminiAdapter, demo CLI
src/compare_context.py  full history vs reduced context (MOCK model)
tests/                  pytest suite (no network, no key)
data/  schemas/         synthetic demo data and the target schema
docs/                   milestone1.md, ai_usage.md, comparison_results.md, traces/
notebook.ipynb          the single notebook; its last section runs the code above
```
