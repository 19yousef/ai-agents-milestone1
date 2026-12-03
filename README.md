# AI Agents, Milestone 1: sales-CSV cleaning agent (tools + state/memory)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/19yousef/ai-agents-milestone1/blob/main/notebook.ipynb)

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

## What is MOCK

- **Model:** `MockModel` is deterministic if-logic with no LLM and no key. It is the default everywhere.
- **Database:** `MockPostgres` is an in-memory stand-in behind the `DBBackend` interface. It allows only insert and select. There is no PostgreSQL code in this milestone.
- **Failures:** `FlakyDB` / `FlakyFileBackend` inject temporary errors for the tool-failure demos and tests.
- **Data:** everything in `data/` is synthetic demo data (fake ids, `@example.com` e-mails).
- **Optional real model:** `GeminiAdapter` is used only if `GEMINI_API_KEY` is set. It is **untested**: it has not been run with a real key.

There are no passwords, API keys or personal data in this repository.

## Run in Colab

Click the badge above and run all cells. The notebook clones this repo, installs `requirements.txt`, runs `pytest`, the context comparison, the four agent demos, and prints the traces. A real model runs only if a `GEMINI_API_KEY` secret exists in Colab Secrets.

## Run locally

Requires Python 3.10 or newer.

```bash
git clone https://github.com/19yousef/ai-agents-milestone1
cd ai-agents-milestone1
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
python -m src.compare_context          # writes docs/comparison_results.md
python -m src.agent --demo all         # writes docs/traces/*.jsonl
python -m src.agent --show-traces
```

**Versions:** `requirements.txt` pins `pydantic==2.14.2` and `pytest==8.4.2`, the versions in a clean Colab where all tests passed. `google-genai` is optional, unpinned and commented out; it is only needed for the untested real-model adapter.

## Demos and traces

`python -m src.agent --demo <name>` runs the MOCK model with a fresh MockPostgres and a seeded RNG. It writes one JSONL line per tool call (`step, tool, args, decision, attempts, status, error_type, latency_ms`) plus a final stop line.

| Demo | Input | Ends with | Trace |
|---|---|---|---|
| `clean` | `data/sales_normal.csv` | final: 46 rows loaded, 2 invalid rows skipped | `docs/traces/clean_run.jsonl` |
| `tool_failure` | `data/sales_tool_failure.csv` + 1 MOCK DB error | final: load succeeds on attempt 2 | `docs/traces/transient_failure_run.jsonl` |
| `controlled_stop` | `data/sales_tool_failure.csv` + 2 MOCK DB errors | stop `tool_failure` (db_connection_error), nothing loaded | `docs/traces/controlled_stop_run.jsonl` |
| `missing_info` | `data/sales_missing_info.csv` | clarify: no customer_id, ambiguous `amt` | `docs/traces/missing_info_run.jsonl` |

`latency_ms` changes between runs; everything else is the same.

## Layout

```
src/tools.py            tool contracts, check(), run_tool(), DBBackend + MockPostgres
src/state.py            AgentState, apply_event, ThreadStore, SessionMemory, build_context
src/agent.py            agent loop, MockModel, optional GeminiAdapter, demo CLI
src/compare_context.py  full history vs reduced context (MOCK model)
tests/                  pytest suite (no network, no key)
data/  schemas/         synthetic demo data and the target schema
docs/                   milestone1.md, ai_usage.md, comparison_results.md, traces/
notebook.ipynb          the single notebook, runs the code above
```
