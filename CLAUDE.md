# CLAUDE.md: AI Agents course, Milestone 1 (tools + state/memory)

I'm a student in a university "AI Agents" course. I must submit "Milestone 1"
(tools + state/memory) as a runnable Git repo. It's 7.5% of my final grade,
scored from 100 points. Deadline: Wednesday 02.12.2026 end of day (the PDF
title says 27.11 but the body says 02.12; treat 02.12 as final, I'm confirming
with the lecturer). Work with me in STAGES (see "Stages" at the bottom): plan
first, then implement, run everything, fix failures. I have about 3 days, so
prefer a small, correct, fully tested scope over a big one.

## My project (fill before starting; if anything is blank, ask me before writing code)
- Approved tool table, including changes agreed in the lecturer's feedback
  (agent problem: clean a sales-transactions CSV and load it into a DB):
  | Tool | Kind | Input | Output | Failures | Approval |
  |---|---|---|---|---|---|
  | profile_file | read | file_path | columns, types, % missing, duplicates, sample | file_not_found, bad_encoding | no |
  | apply_transform | compute on an intermediate copy | operation from an allowlist + params | new intermediate file + rows changed | unknown_operation, invalid_arguments, column_missing | no (allowlist only) |
  | validate_data | compute | intermediate file + target schema | ok + errors with row numbers | schema_not_found | no |
  | load_to_db | write (PostgreSQL; MOCK in Milestone 1) | intermediate file, table, batch_id | rows_loaded, rows_verified, batch_id | db_connection_error, duplicate_batch, schema_mismatch, row_count_mismatch | yes, if >10% of rows were rejected |
  apply_transform allowlist: rename_column, cast_type (dd/mm/yyyy -> ISO via
  source_format), drop_duplicates, fill_missing, drop_missing, strip_whitespace,
  mask_pii (email|phone|id).
- Names for every document: solo submission: Yousef Ishan (יוסף עישאן).
  The contribution table must be true; never invent it.
- Doc language: docs/milestone1.md and docs/ai_usage.md in Hebrew.
  Code, comments, file names and README in English.
- Course-published package versions (from the course site or the class Colab
  notebooks): pydantic==2.14.2, pytest==8.4.2 (installed in a clean Colab,
  where all 86 tests passed). Pin requirements.txt to EXACTLY these.
  google-genai stays optional, commented and unpinned (Gemini adapter untested).
  Never guess versions.
- GitHub repo: ai-agents-milestone1 (public, so a Colab `git clone` works).
  URL: https://github.com/19yousef/ai-agents-milestone1
- The tools must serve MY agent's problem. Do not reuse the lecturer's example
  tools (search_docs, get_deadlines, ...) unless they are in my table.
- If any of my tools writes or changes something (DB load, file write, send),
  treat it as a side-effect tool: no blind retries, use an idempotency key or an
  approval flag, and test it against a mock/in-memory stand-in (no real
  PostgreSQL/API in tests).

## Rubric (spend effort in proportion)
Tool contracts, input validation, permissions: 25 | Failure handling and tests
(valid/invalid/transient): 25 | State + conversation isolation: 20 |
Full vs reduced context comparison: 10 | Agent loop, traces, reproducibility
from README: 10 | Docs, AI appendix, contribution table: 10.

## Deliverables (all in this one Git repo)
1. README.md: install + run steps, "Open in Colab" link to the notebook,
   requirements.txt with exact versions, demo data only. No passwords, API keys
   or personal data anywhere, including git history.
2. For EVERY tool in my table, an explicit contract: name, description (what it
   does, when to use it, when NOT to), input schema, output schema. Before
   execution: input validation AND permission check. Output: structured JSON.
   Separate transient errors (timeout, 429, 503) from permanent ones (400/404/
   403, bad output format). Explicit per-call timeout and retry budget.
3. At least 3 tests per tool, all run by one `pytest` command with no external
   service and no key, using a mock model/tools explicitly labeled as mock:
   (a) valid input -> structured ok result; (b) invalid input -> rejected BEFORE
   execution (assert the underlying service was never called); (c) transient
   failure -> retries with backoff then succeeds (assert expected call count).
4. State/memory: AgentState schema in code; a test proving two separate
   conversations never mix; a comparison of full history vs reduced context.
5. Agent loop: runs a tool, receives the observation, stops on a stop condition.
   Save trace files for one clean run and one run containing a transient
   failure in docs/traces/.
6. docs/milestone1.md, max 2 pages: execution decision and result (who decides
   to run the tool, based on what, and what follows), state schema + rationale,
   comparison results, known limitations, contribution table (who did what, must
   be true).
7. docs/ai_usage.md: tool and model, date, purpose, key prompts, parts
   integrated, corrections, tests actually run. Distinguish real runs from
   anything the model merely suggested.

Layout: README.md, requirements.txt, notebook.ipynb, .gitignore,
src/{tools.py,state.py,agent.py}, tests/, docs/{milestone1.md,ai_usage.md,traces/}

## Environment rules
- Code in .py files (src/, tests/); the single notebook only runs it.
- Must run top to bottom in a CLEAN Google Colab: git clone, pip install -r
  requirements.txt, pytest, agent demo. Default = mock model, no key. Use the
  real model only if a key is set in Colab Secrets / env var (free-tier API,
  e.g. Gemini). Never commit a key; keep .gitignore; scan for secrets before
  every commit and over the full history.
- I develop on Windows. Keep commands and paths cross-platform (use pathlib).

## Design guidance from the course lectures (follow this style)
Lecture 2 (tools):
- The model REQUESTS; the code DECIDES. Schema guides, validation is code.
  pydantic models with extra="forbid" and Field constraints (min/max length,
  ge/le, enums), a tool allowlist, least privilege per tool.
- Reject bad calls with a clear structured error. Never silently fix them.
- A run_tool wrapper: check(name,args) [validation + permission] -> execute with
  timeout -> on TransientError retry with exponential backoff (+ jitter) within
  the retry budget -> ok(data)={"status":"ok","data":...} or
  err(type,message,retryable)={"status":"error","error":{...}}.
  No secrets or stack traces in errors; truncate oversized output.
- Retry only idempotent/read-only calls; never blindly retry side-effect calls.
- An empty result is not a failure: report "not found", never invent.
- Log each execution as {step, tool, args, decision: executed|rejected,
  attempts, status, latency_ms}.

Lecture 3 (state/memory/context):
- Keep three things distinct: application state, conversation history,
  persistent memory. AgentState(thread_id, user_id, step, messages, summary).
  ALL updates go through one function (apply_event) returning a NEW immutable
  state, with the step budget enforced there.
- Conversation key = thread_id; long-term memory key = user_id; both required.
  Identity comes from the SESSION, never from the model: memory tools must have
  NO user_id argument and reject unexpected fields.
- Isolation tests (at least): two threads/users don't mix; access to another
  user's thread is rejected; one user's saved notes are invisible to another;
  a delete function removes all of one user's stored data. Minimal storage, no
  sensitive data.
- One build_context(state, notes, strategy, last_n, budget, query) function
  decides what goes to the model (system prompt and notes never truncated;
  when truncating, keep the newest messages). Estimate tokens at ~4 chars/token.
- Comparison design: ONE long artificial conversation (about 12+ messages)
  where the needed fact appears in the FIRST message and the final question
  depends on it. Run it twice: full history vs reduced context (last-N, and
  optionally notes or summary + last-N). Table columns: strategy, context size
  (messages and chars/estimated tokens), whether the answer is correct, what is
  lost. Define "correct" deterministically for the mock (the required fact is
  present in the context the mock model received, and the mock answers only
  from that context) and say so in the doc. If a real model is run, report it
  separately and label it as real. Never fabricate numbers.

Lecture 1 (loop):
- decide -> validate+execute -> observe -> decide again, or stop. Stop
  conditions: final answer, clarification needed, step budget exhausted,
  repeated failure. The step limit does NOT replace a per-call timeout.
- A deterministic mock decision function (plain if-logic, no LLM) makes tests
  free and reproducible. The model adapter must be swappable without touching
  validation, execution or stop logic.

## How to work
1. Read everything; ask me ONE short batch of questions for anything missing
   (tool table, versions, repo URL).
2. Show a short plan (files, each tool's contract, state schema, the comparison
   scenario, how the transient-failure trace is produced). Wait for my OK.
3. Implement in small steps, run pytest after each step. Every number in the
   docs and every trace must come from a real run. Label mocks as mock.
4. Final verification: fresh virtualenv + pip install -r requirements.txt, one
   `pytest` command passes, notebook flow reproduced as a script, secrets grep
   (working tree and history), and the assignment's checklist: repo accessible,
   commit ID recorded, 3 tests per tool, no-mixing test, traces in
   docs/traces, both docs exist with all names. Report a pass/fail line per item.
5. Keep code simple enough that I can explain every line myself (each student
   must explain code and design decisions in the final presentation). Comment
   non-obvious design choices.
6. Prepare commits but do NOT commit or push without asking me, and tell me
   which commit ID to submit.
7. After each stage, append that stage's real AI usage to docs/ai_usage.md
   (date, purpose, key prompts, what was integrated, tests actually run).

## Stages (I will send one short prompt per stage)
- Stage 0: questions + plan only, no code.
- Stage 1: src/tools.py + tests/test_tools.py (contracts, validation,
  permissions, run_tool, retries, 3 tests per tool).
- Stage 2: src/state.py + isolation tests + build_context + comparison script.
- Stage 3: src/agent.py + docs/traces/ + notebook + README.
- Stage 4: docs/milestone1.md (Hebrew, max 2 pages) + ai_usage.md + final
  verification and checklist.

## Milestone 2 (LangGraph, due Wednesday 16.12.2026 end of day)
- The Stage 0-4 rules above are for Milestone 1 ONLY. Milestone 1 is done.
- Milestone 2 converts the same agent logic to a LangGraph StateGraph and uses
  the stages I send in chat. Follow those, not the list above.
