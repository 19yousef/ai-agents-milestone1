"""Parquet input (proposal scope: "CSV or Parquet").
MOCK model, MOCK database, temporary sandbox: no network, no key."""

import csv
from datetime import date, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import REPO
from src.tools import _parse_csv, _parse_parquet, run_tool
from test_graph import NORMAL, SUCCESS_TRACE, make_env, raw_emails, start, stored_bytes

PARQUET = NORMAL.replace(".csv", ".parquet")


def test_sample_parquet_holds_the_same_rows_as_the_csv():
    """data/sales_normal.parquet was written from data/sales_normal.csv, all columns as text."""
    data = REPO / "data"
    assert (_parse_parquet((data / "sales_normal.parquet").read_bytes())
            == _parse_csv((data / "sales_normal.csv").read_bytes()))


def test_parquet_file_runs_the_whole_graph_and_loads_the_same_rows_as_csv(sandbox):
    env = make_env(sandbox)
    out = start(env, PARQUET)
    assert out["trace"] == SUCCESS_TRACE and out["stop_reason"] == "final" and out["step"] == 8
    assert ("60 rows read, 12 duplicates removed, 2 invalid rows found, 46 loaded, "
            "46 verified") in out["answer"]
    from_csv = make_env(sandbox)
    start(from_csv, NORMAL)
    rows = env.db.snapshot()["sales"]
    assert len(rows) == 46 and rows == from_csv.db.snapshot()["sales"]
    assert not [e for e in raw_emails(sandbox) if e in stored_bytes(env)]   # still masked


def test_typed_columns_and_nulls(sandbox, make_ctx):
    """Real Parquet files have typed columns: numbers, dates and nulls, not only text."""
    with open(sandbox / "data" / "sales_tool_failure.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))                                      # 20 valid rows
    for r in rows:
        r["date"] = datetime.strptime(r["date"], "%d/%m/%Y").date()
        r["quantity"], r["unit_price"] = int(r["quantity"]), float(r["unit_price"])
    expected_date = rows[1]["date"].isoformat()
    rows[0]["quantity"] = None                                              # 1 of 20 is invalid
    pq.write_table(pa.Table.from_pylist(rows), sandbox / "data" / "typed.parquet")
    profile = run_tool("profile_file", {"file_path": "data/typed.parquet"}, make_ctx())["data"]
    columns = {c["name"]: (c["inferred_type"], c["missing_pct"]) for c in profile["columns"]}
    assert columns["quantity"] == ("int", 5.0)                              # null = missing
    assert columns["date"] == ("date", 0.0) and columns["unit_price"] == ("float", 0.0)
    env = make_env(sandbox)
    out = start(env, "Please clean data/typed.parquet and load it into the sales table.")
    loaded = env.db.snapshot()["sales"]
    assert out["stop_reason"] == "final" and len(loaded) == 19
    assert "1 invalid rows found, 19 loaded" in out["answer"]
    assert loaded[0]["date"] == expected_date and loaded[0]["quantity"] == str(rows[1]["quantity"])


def write_bad(kind, path):
    if kind == "corrupt":
        path.write_bytes(b"this is not a Parquet file")
    elif kind == "timestamp":
        pq.write_table(pa.table({"date": [datetime(2026, 2, 8, 10, 30)]}), path)
    else:
        pq.write_table(pa.table({"date": [date(2026, 2, 8)] * 5_001}), path)


@pytest.mark.parametrize("kind, error", [("corrupt", "bad_encoding"),
                                         ("timestamp", "unsupported_type"),
                                         ("too_long", "too_many_rows")])
def test_bad_parquet_is_a_permanent_error_and_loads_nothing(sandbox, make_ctx, kind, error):
    write_bad(kind, sandbox / "data" / "bad.parquet")
    log = []
    result = run_tool("profile_file", {"file_path": "data/bad.parquet"}, make_ctx(), trace=log)
    assert result["error"]["type"] == error and result["error"]["retryable"] is False
    assert log[0]["attempts"] == 1                                          # not retried
    env = make_env(sandbox)
    out = start(env, "Please clean data/bad.parquet and load it into the sales table.")
    assert out["stop_reason"] == "tool_failure" and error in out["answer"]
    assert env.db.snapshot() == {"sales": [], "load_log": []}


@pytest.mark.parametrize("tool, args", [
    ("validate_data", {"schema_name": "sales"}),
    ("load_to_db", {"table": "sales", "batch_id": "b_12345678"})])
def test_validate_and_load_accept_only_the_csv_copies(make_ctx, tool, args):
    ctx = make_ctx()
    result = run_tool(tool, {"file_path": "data/sales_normal.parquet", **args}, ctx)
    assert result["error"]["type"] == "invalid_arguments"
    assert ctx.files.calls == 0 and ctx.db.calls == 0                       # never executed


def test_other_file_types_are_still_rejected_before_any_tool_runs(sandbox):
    out = start(make_env(sandbox), "Please clean data/sales_normal.xlsx.")
    assert out["trace"] == ["PRECHECK:FILE_REJECTED", "FAILED"] and out["step"] == 0
    assert ".csv and .parquet" in out["answer"]
