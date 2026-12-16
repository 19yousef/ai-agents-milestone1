"""Tools for the sales-CSV cleaning agent (Milestone 1).

Design rule from the course: the model REQUESTS a tool call, the code DECIDES.
Every call goes through run_tool():

    check(name, args, ctx)  -> allowlist + input validation + permission check
    execute with timeout    -> per-call timeout in a worker thread
    retry on TransientError -> exponential backoff + jitter, only if the tool allows it
    validate the output     -> pydantic output model, else permanent "bad_output"
    return ok(data) / err(type, message, retryable)

The four tools are exactly the ones from the approved proposal:
profile_file, apply_transform, validate_data, load_to_db.

The database is reached only through the DBBackend interface. In Milestone 1 the
only implementation is MockPostgres (an in-memory MOCK). A real PostgreSQL
adapter is planned for later milestones behind the same interface.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Optional

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# ---------------------------------------------------------------------------
# Limits and constants
# ---------------------------------------------------------------------------

MAX_SAMPLE_VALUE_CHARS = 80    # truncate long cell values in profile samples
MAX_LISTED_ITEMS = 50          # truncate long error / row lists in outputs
MAX_MESSAGE_CHARS = 300        # truncate error messages
APPROVAL_THRESHOLD_PCT = 10.0  # load_to_db needs approval above this rejected %
MAX_PARQUET_ROWS = 5_000       # Parquet is compressed, so a small file can hold many rows

READ_DIRS = ("data", "work")   # tools may read only from these sandbox folders
WRITE_DIR = "work"             # apply_transform may write only here
SCHEMA_DIR = "schemas"

# Allowlisted tables -> name of the schema file that defines their columns.
TABLE_SCHEMAS = {"sales": "sales"}

SALES_COLUMNS = ["transaction_id", "customer_id", "date", "product",
                 "unit_price", "quantity", "total_amount", "email"]
# Columns of the (mock) database tables. "batch_id" lets us re-count a batch.
DB_TABLES = {
    "sales": SALES_COLUMNS + ["batch_id"],
    "load_log": ["batch_id", "file_hash", "loaded_at", "rows_loaded", "rows_verified"],
}

# ---------------------------------------------------------------------------
# Errors and result envelopes
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """Base error. `type` is a short machine-readable code, e.g. file_not_found."""

    retryable = False

    def __init__(self, type_: str, message: str, details: Optional[dict] = None):
        super().__init__(message)
        self.type = type_
        self.message = message
        self.details = details


class TransientError(ToolError):
    """Temporary failure (timeout, 429, 503, DB connection). May succeed on retry."""

    retryable = True


class PermanentError(ToolError):
    """Will fail again with the same input (400/403/404, bad output). Never retried."""

    retryable = False


def ok(data: dict) -> dict:
    return {"status": "ok", "data": data}


def err(type_: str, message: str, retryable: bool, details: Optional[dict] = None) -> dict:
    error = {"type": type_, "message": _truncate(message, MAX_MESSAGE_CHARS),
             "retryable": retryable}
    if details:
        error["details"] = details
    return {"status": "error", "error": error}


def _truncate(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Backends: files and database (interfaces + implementations)
# ---------------------------------------------------------------------------


class FileBackend(ABC):
    """File access used by the tools. Swappable so tests can spy on / break it."""

    @abstractmethod
    def read_bytes(self, path: Path) -> bytes: ...

    @abstractmethod
    def write_bytes(self, path: Path, data: bytes) -> None: ...


class LocalFileBackend(FileBackend):
    def read_bytes(self, path: Path) -> bytes:
        return path.read_bytes()  # raises FileNotFoundError if missing

    def write_bytes(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class DBBackend(ABC):
    """Database interface. MockPostgres implements it now; a real PostgreSQL
    adapter can implement it later without changing the tools or tests."""

    @abstractmethod
    def begin(self) -> int: ...

    @abstractmethod
    def insert(self, tx: int, table: str, rows: list[dict]) -> None: ...

    @abstractmethod
    def select(self, tx: int, table: str, where: Optional[dict] = None) -> list[dict]: ...

    @abstractmethod
    def count(self, tx: int, table: str, where: Optional[dict] = None) -> int: ...

    @abstractmethod
    def commit(self, tx: int) -> None: ...

    @abstractmethod
    def rollback(self, tx: int) -> None: ...


class MockPostgres(DBBackend):
    """MOCK in-memory stand-in for PostgreSQL (Milestone 1 only, no real DB).

    Data surface is insert + select only: there is no update, delete, drop or
    raw SQL, so no tool can destroy data. Inserted rows are staged per
    transaction and become visible to others only on commit; rollback discards
    them, so a failed attempt writes nothing.
    """

    def __init__(self, tables: Optional[dict[str, list[str]]] = None):
        self._columns = {t: list(c) for t, c in (tables or DB_TABLES).items()}
        self._committed: dict[str, list[dict]] = {t: [] for t in self._columns}
        self._staged: dict[int, dict[str, list[dict]]] = {}
        self._next_tx = 1

    def begin(self) -> int:
        tx = self._next_tx
        self._next_tx += 1
        self._staged[tx] = {t: [] for t in self._columns}
        return tx

    def insert(self, tx: int, table: str, rows: list[dict]) -> None:
        if table not in self._columns:
            raise PermanentError("schema_mismatch", f"unknown table '{table}'")
        expected = set(self._columns[table])
        for row in rows:
            if set(row) != expected:
                raise PermanentError("schema_mismatch", f"row columns do not match table '{table}'")
        self._staged[tx][table].extend(dict(r) for r in rows)

    def select(self, tx: int, table: str, where: Optional[dict] = None) -> list[dict]:
        if table not in self._columns:
            raise PermanentError("schema_mismatch", f"unknown table '{table}'")
        rows = self._committed[table] + self._staged.get(tx, {}).get(table, [])
        where = where or {}
        return [dict(r) for r in rows if all(r.get(k) == v for k, v in where.items())]

    def count(self, tx: int, table: str, where: Optional[dict] = None) -> int:
        return len(self.select(tx, table, where))

    def commit(self, tx: int) -> None:
        for table, rows in self._staged.pop(tx).items():
            self._committed[table].extend(rows)

    def rollback(self, tx: int) -> None:
        self._staged.pop(tx, None)

    def snapshot(self) -> dict[str, list[dict]]:
        """Copy of all committed rows (used by tests and demos to inspect the DB)."""
        return {t: [dict(r) for r in rows] for t, rows in self._committed.items()}


class FlakyDB(DBBackend):
    """MOCK wrapper: begin() raises db_connection_error `fail_times` times, then
    delegates to the wrapped DB. Used to produce the transient-failure scenario."""

    def __init__(self, inner: DBBackend, fail_times: int):
        self.inner = inner
        self.fail_times = fail_times
        self.begin_calls = 0

    def begin(self) -> int:
        self.begin_calls += 1
        if self.begin_calls <= self.fail_times:
            raise TransientError("db_connection_error", "MOCK: database connection refused (503)")
        return self.inner.begin()

    def insert(self, tx, table, rows):
        return self.inner.insert(tx, table, rows)

    def select(self, tx, table, where=None):
        return self.inner.select(tx, table, where)

    def count(self, tx, table, where=None):
        return self.inner.count(tx, table, where)

    def commit(self, tx):
        return self.inner.commit(tx)

    def rollback(self, tx):
        return self.inner.rollback(tx)


class FlakyFileBackend(FileBackend):
    """MOCK wrapper: read_bytes() raises a transient error `fail_times` times."""

    def __init__(self, inner: FileBackend, fail_times: int, error_type: str = "unavailable"):
        self.inner = inner
        self.fail_times = fail_times
        self.error_type = error_type
        self.read_calls = 0

    def read_bytes(self, path: Path) -> bytes:
        self.read_calls += 1
        if self.read_calls <= self.fail_times:
            raise TransientError(self.error_type, f"MOCK: storage temporarily failed ({self.error_type})")
        return self.inner.read_bytes(path)

    def write_bytes(self, path: Path, data: bytes) -> None:
        self.inner.write_bytes(path, data)


# ---------------------------------------------------------------------------
# Session context (comes from the session, never from the model)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolContext:
    """Read-only snapshot passed to every tool call.

    It is built from the agent state before each call. Tools never change it:
    validate_data returns its record and the agent loop stores it in the state
    (ValidationRecorded event); approvals arrive the same way (BatchApproved).
    """

    user_id: str
    thread_id: str
    sandbox_root: Path
    files: FileBackend
    db: DBBackend
    allowed_tools: frozenset = frozenset({"profile_file", "apply_transform",
                                          "validate_data", "load_to_db"})
    validations: Mapping[str, dict] = field(default_factory=dict)  # file key -> record
    approved_batches: frozenset = frozenset()
    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    base_delay_s: float = 0.2
    timeout_s_override: Optional[float] = None  # tests use a tiny timeout
    # The LangGraph version passes 1: one attempt per call, the graph does the retrying.
    # None (default) = the tool's own retry budget. It can only lower that budget.
    max_attempts_override: Optional[int] = None

    def __post_init__(self):
        # Make the mappings read-only so a tool cannot change the snapshot.
        object.__setattr__(self, "validations", MappingProxyType(dict(self.validations)))
        object.__setattr__(self, "sandbox_root", Path(self.sandbox_root).resolve())


def record_from_validation(data: dict) -> dict:
    """What the agent stores in its state after a successful validate_data call.
    load_to_db relies on these numbers (from code), never on the model's claims."""
    keys = ("file_path", "schema_name", "file_hash", "total_rows", "valid_rows", "rejected_pct")
    return {k: data[k] for k in keys}


# ---------------------------------------------------------------------------
# Small helpers: sandbox paths, CSV parsing, type checks
# ---------------------------------------------------------------------------


def _sandbox_path(ctx: ToolContext, rel: str, allowed_dirs=READ_DIRS) -> Path:
    """Resolve a relative path and make sure it stays inside an allowed folder.
    Blocks absolute paths and '..' traversal (least privilege)."""
    if Path(rel).is_absolute() or "\\" in rel:
        raise PermanentError("permission_denied", "only relative sandbox paths are allowed")
    resolved = (ctx.sandbox_root / rel).resolve()
    for d in allowed_dirs:
        if resolved.is_relative_to((ctx.sandbox_root / d).resolve()):
            return resolved
    raise PermanentError("permission_denied",
                         f"path must be inside one of: {', '.join(allowed_dirs)}/")


def _file_key(ctx: ToolContext, path: Path) -> str:
    """Normalized key used to remember a file's validation, e.g. 'work/x.csv'."""
    return path.relative_to(ctx.sandbox_root).as_posix()


def _read_file(ctx: ToolContext, path: Path) -> bytes:
    try:
        return ctx.files.read_bytes(path)
    except FileNotFoundError:
        raise PermanentError("file_not_found", f"file not found: {_file_key(ctx, path)}")


def _parse_csv(raw: bytes) -> tuple[list[str], list[dict]]:
    """Parse UTF-8 CSV bytes. Cell values are kept as plain strings (data only)."""
    try:
        text = raw.decode("utf-8-sig")  # strict: invalid bytes -> error, never guessed
    except UnicodeDecodeError:
        raise PermanentError("bad_encoding", "file is not valid UTF-8")
    reader = csv.DictReader(io.StringIO(text))
    header = list(reader.fieldnames or [])
    rows = [{c: (row.get(c) or "") for c in header} for row in reader]
    return header, rows


def _parquet_type_ok(t: pa.DataType) -> bool:
    return (pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_integer(t)
            or pa.types.is_floating(t) or pa.types.is_date(t))


def _parse_parquet(raw: bytes) -> tuple[list[str], list[dict]]:
    """Parse Parquet bytes into the same shape as _parse_csv: every value is a string.
    Numbers become their text, dates become ISO text, null and NaN become ""."""
    try:
        file = pq.ParquetFile(io.BytesIO(raw))
        if file.metadata.num_rows > MAX_PARQUET_ROWS:      # known before the data is read
            raise PermanentError("too_many_rows", f"more than {MAX_PARQUET_ROWS} rows")
        bad = [f.name for f in file.schema_arrow if not _parquet_type_ok(f.type)]
        if bad:                                            # e.g. timestamp, list: never guessed
            raise PermanentError("unsupported_type", "only text, number and date columns are "
                                 f"supported; change: {', '.join(bad)}")
        table = file.read()
    except (pa.ArrowException, OSError):
        raise PermanentError("bad_encoding", "file is not a valid Parquet file")
    header = list(table.column_names)
    rows = [{c: "" if r[c] is None or r[c] != r[c] else str(r[c]) for c in header}  # NaN != NaN
            for r in table.to_pylist()]
    return header, rows


def _parse_table(path: Path, raw: bytes) -> tuple[list[str], list[dict]]:
    """The user's file may be CSV or Parquet. Everything the agent writes is CSV."""
    return _parse_parquet(raw) if path.suffix == ".parquet" else _parse_csv(raw)


def _to_csv(header: list[str], rows: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=header, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


_INT_RE = re.compile(r"-?\d+")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DMY_DATE_RE = re.compile(r"\d{2}/\d{2}/\d{4}")


def _is_int(v: str) -> bool:
    return bool(_INT_RE.fullmatch(v))


def _is_float(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


def _is_iso_date(v: str) -> bool:
    if not _ISO_DATE_RE.fullmatch(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def _infer_type(values: list[str]) -> str:
    present = [v.strip() for v in values if v.strip()]
    if not present:
        return "empty"
    if all(_is_int(v) for v in present):
        return "int"
    if all(_is_float(v) for v in present):
        return "float"
    if all(_is_iso_date(v) or _DMY_DATE_RE.fullmatch(v) for v in present):
        return "date"
    return "str"


# ---------------------------------------------------------------------------
# Tool 1: profile_file (read-only)
# ---------------------------------------------------------------------------

# The user's own file. Only profile_file and apply_transform may read Parquet.
SourcePath = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_./-]+\.(csv|parquet)$",
                   description="Relative path inside the sandbox, e.g. data/sales_normal.csv "
                               "or data/sales_normal.parquet")
# validate_data and load_to_db get the cleaned intermediate file, which is always CSV.
CsvPath = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_./-]+\.csv$",
                description="Relative path inside the sandbox, e.g. work/sales_normal__1a2b.csv")


class ProfileFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str = SourcePath
    sample_rows: int = Field(default=5, ge=1, le=20)


class ColumnProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    inferred_type: Literal["int", "float", "date", "str", "empty"]
    missing_pct: float = Field(ge=0, le=100)


class ProfileFileOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str
    row_count: int = Field(ge=0)
    columns: list[ColumnProfile]
    duplicate_rows: int = Field(ge=0)
    sample: list[dict[str, str]]


def _check_profile(args: ProfileFileInput, ctx: ToolContext) -> None:
    _sandbox_path(ctx, args.file_path)


def _exec_profile(args: ProfileFileInput, ctx: ToolContext) -> dict:
    path = _sandbox_path(ctx, args.file_path)
    header, rows = _parse_table(path, _read_file(ctx, path))
    columns = []
    for c in header:
        values = [r[c] for r in rows]
        missing = sum(1 for v in values if not v.strip())
        columns.append({
            "name": c,
            "inferred_type": _infer_type(values),
            "missing_pct": round(100 * missing / len(rows), 2) if rows else 0.0,
        })
    seen, dupes = set(), 0
    for r in rows:
        key = tuple(r[c] for c in header)
        dupes += key in seen
        seen.add(key)
    # Sample values are truncated and returned as plain strings: data, not instructions.
    sample = [{c: _truncate(r[c], MAX_SAMPLE_VALUE_CHARS) for c in header}
              for r in rows[: args.sample_rows]]
    return {"file_path": _file_key(ctx, path), "row_count": len(rows),
            "columns": columns, "duplicate_rows": dupes, "sample": sample}


# ---------------------------------------------------------------------------
# Tool 2: apply_transform (compute; writes only a NEW file in work/)
# ---------------------------------------------------------------------------

ColumnName = Field(min_length=1, max_length=64)


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RenameColumnParams(_Params):
    old: str = ColumnName
    new: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class CastTypeParams(_Params):
    column: str = ColumnName
    to: Literal["int", "float", "str", "date"]
    # Allowlisted source date formats; output dates are always ISO (YYYY-MM-DD).
    source_format: Optional[Literal["%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y", "%d.%m.%Y"]] = None

    @model_validator(mode="after")
    def _format_only_for_dates(self):
        if self.source_format is not None and self.to != "date":
            raise ValueError("source_format is only allowed when to='date'")
        return self


class DropDuplicatesParams(_Params):
    pass


class FillMissingParams(_Params):
    column: str = ColumnName
    value: str = Field(min_length=1, max_length=100)


class ColumnParams(_Params):
    column: str = ColumnName


class MaskPiiParams(_Params):
    column: str = ColumnName
    kind: Literal["email", "phone", "id"]


# The operation allowlist. Anything else -> unknown_operation (checked before pydantic).
OPERATIONS: dict[str, type[_Params]] = {
    "rename_column": RenameColumnParams,
    "cast_type": CastTypeParams,
    "drop_duplicates": DropDuplicatesParams,
    "fill_missing": FillMissingParams,
    "drop_missing": ColumnParams,
    "strip_whitespace": ColumnParams,
    "mask_pii": MaskPiiParams,
}


class ApplyTransformInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        # Shown in the contract so the model sees each operation's params.
        json_schema_extra={"x-params-by-operation": {
            op: model.model_json_schema() for op, model in OPERATIONS.items()}},
    )
    input_path: str = SourcePath
    operation: Literal["rename_column", "cast_type", "drop_duplicates", "fill_missing",
                       "drop_missing", "strip_whitespace", "mask_pii"]
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_params(self):
        # Validate params with the operation's own strict model (extra="forbid").
        self.params = OPERATIONS[self.operation].model_validate(self.params).model_dump()
        return self


class TransformOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    output_path: str
    operation: str
    params: dict[str, Any]        # the validated params, so each result says what ran
    rows_in: int = Field(ge=0)
    rows_out: int = Field(ge=0)
    rows_changed: int = Field(ge=0)
    failed_rows: list[int]        # data-row numbers (1 = first data row), truncated
    failed_count: int = Field(ge=0)


def _pre_check_transform(args: dict) -> None:
    op = args.get("operation") if isinstance(args, dict) else None
    if op not in OPERATIONS:
        raise PermanentError("unknown_operation",
                             f"operation must be one of: {', '.join(OPERATIONS)}")


def _check_transform(args: ApplyTransformInput, ctx: ToolContext) -> None:
    _sandbox_path(ctx, args.input_path)


def _mask(value: str, kind: str) -> Optional[str]:
    """Return the masked value, or None if the value can't be masked as `kind`."""
    if kind == "email":
        if "***@" in value:            # already masked -> unchanged (idempotent)
            return value
        local, sep, domain = value.partition("@")
        if not sep or not local or not domain:
            return None
        return f"{local[0]}***@{domain}"
    digits = re.sub(r"\D", "", value)
    keep = 2 if kind == "phone" else 3
    if len(digits) <= keep:
        return None
    return "*" * (len(digits) - keep) + digits[-keep:]


def _require_column(header: list[str], column: str) -> None:
    if column not in header:
        raise PermanentError("column_missing", f"column '{column}' not found",
                             {"available_columns": header})


def _exec_transform(args: ApplyTransformInput, ctx: ToolContext) -> dict:
    src = _sandbox_path(ctx, args.input_path)
    raw = _read_file(ctx, src)
    header, rows = _parse_table(src, raw)
    op, p = args.operation, args.params
    out_header, out_rows, changed, failed = list(header), [], 0, []

    if op == "rename_column":
        _require_column(header, p["old"])
        if p["new"] in header:
            raise PermanentError("invalid_arguments", f"column '{p['new']}' already exists")
        out_header = [p["new"] if c == p["old"] else c for c in header]
        out_rows = [{(p["new"] if k == p["old"] else k): v for k, v in r.items()} for r in rows]
    elif op == "drop_duplicates":
        seen = set()
        for r in rows:
            key = tuple(r[c] for c in header)
            if key not in seen:
                seen.add(key)
                out_rows.append(r)
    elif op == "drop_missing":
        _require_column(header, p["column"])
        out_rows = [r for r in rows if r[p["column"]].strip()]
    else:  # per-cell operations on one column
        col = p["column"]
        _require_column(header, col)
        for i, r in enumerate(rows, start=1):
            r = dict(r)
            old = r[col]
            new = old
            if op == "strip_whitespace":
                new = old.strip()
            elif op == "fill_missing":
                new = p["value"] if not old.strip() else old
            elif old.strip():  # cast_type / mask_pii skip empty cells
                try:
                    if op == "cast_type":
                        new = _cast(old.strip(), p["to"], p["source_format"])
                    else:  # mask_pii
                        masked = _mask(old.strip(), p["kind"])
                        if masked is None:
                            raise ValueError
                        new = masked
                except ValueError:
                    failed.append(i)  # reported, value left unchanged: never silently fixed
            changed += new != old
            r[col] = new
            out_rows.append(r)

    if op in ("drop_duplicates", "drop_missing"):
        changed = len(rows) - len(out_rows)

    # Deterministic output name: same input + op + params -> same file, so a retry is safe.
    digest = _sha256(raw + op.encode() + json.dumps(p, sort_keys=True).encode())[:12]
    base = src.stem.split("__")[0]
    out_path = ctx.sandbox_root / WRITE_DIR / f"{base}__{digest}.csv"
    _sandbox_path(ctx, _file_key(ctx, out_path), allowed_dirs=(WRITE_DIR,))  # write only to work/
    ctx.files.write_bytes(out_path, _to_csv(out_header, out_rows))
    return {"output_path": _file_key(ctx, out_path), "operation": op, "params": p,
            "rows_in": len(rows), "rows_out": len(out_rows), "rows_changed": changed,
            "failed_rows": failed[:MAX_LISTED_ITEMS], "failed_count": len(failed)}


def _cast(value: str, to: str, source_format: Optional[str]) -> str:
    if to == "int":
        if not _is_int(value):
            raise ValueError
        return str(int(value))
    if to == "float":
        return f"{float(value):.2f}"
    if to == "date":
        return datetime.strptime(value, source_format or "%Y-%m-%d").date().isoformat()
    return value


# ---------------------------------------------------------------------------
# Tool 3: validate_data (read-only)
# ---------------------------------------------------------------------------


class ValidateDataInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str = CsvPath
    # A schema NAME, not a path, so it cannot point outside schemas/.
    schema_name: str = Field(min_length=1, max_length=40, pattern=r"^[a-z_]+$")


class ValidationErrorItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row: int = Field(ge=0)  # 0 = file-level problem, 1 = first data row
    column: str
    problem: str


class ValidateDataOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool
    file_path: str
    schema_name: str
    file_hash: str
    total_rows: int = Field(ge=0)
    valid_rows: int = Field(ge=0)
    rejected_rows: int = Field(ge=0)
    rejected_pct: float = Field(ge=0, le=100)
    missing_columns: list[str]
    extra_columns: list[str]
    errors: list[ValidationErrorItem]
    errors_truncated: int = Field(ge=0)


def _check_validate(args: ValidateDataInput, ctx: ToolContext) -> None:
    _sandbox_path(ctx, args.file_path)


def _load_schema(ctx: ToolContext, name: str) -> dict:
    path = ctx.sandbox_root / SCHEMA_DIR / f"{name}.json"
    try:
        return json.loads(ctx.files.read_bytes(path).decode("utf-8"))
    except FileNotFoundError:
        raise PermanentError("schema_not_found", f"schema '{name}' not found")


def _check_value(value: str, rule: dict) -> Optional[str]:
    """Return a problem description, or None if the value is fine."""
    if not value.strip():
        return "missing value" if rule.get("required") else None
    t = rule["type"]
    if t == "int" and not _is_int(value):
        return "not an integer"
    if t == "float" and not _is_float(value):
        return "not a number"
    if t == "date" and not _is_iso_date(value):
        return "not an ISO date (YYYY-MM-DD)"
    if "min" in rule and t in ("int", "float") and float(value) < rule["min"]:
        return f"below minimum {rule['min']}"
    if "max_length" in rule and len(value) > rule["max_length"]:
        return f"longer than {rule['max_length']} characters"
    if "pattern" in rule and not re.fullmatch(rule["pattern"], value):
        return "does not match the required pattern"
    return None


def _validate_rows(header: list[str], rows: list[dict], schema: dict):
    """Shared by validate_data and load_to_db. Returns
    (valid_row_indexes, errors, missing_columns, extra_columns)."""
    cols = schema["columns"]
    missing = [c for c in cols if c not in header]
    extra = [c for c in header if c not in cols]
    errors = [{"row": 0, "column": c, "problem": "required column missing"} for c in missing]
    if missing:  # without required columns no row can be valid
        return [], errors, missing, extra
    valid, seen_keys = [], {k: set() for k in schema.get("unique", [])}
    for i, r in enumerate(rows, start=1):
        row_ok = True
        for c, rule in cols.items():
            problem = _check_value(r[c], rule)
            if problem:
                errors.append({"row": i, "column": c, "problem": problem})
                row_ok = False
        for k, seen in seen_keys.items():
            if r[k] in seen:
                errors.append({"row": i, "column": k, "problem": "duplicate key"})
                row_ok = False
            seen.add(r[k])
        if row_ok:
            valid.append(i - 1)
    return valid, errors, missing, extra


def _exec_validate(args: ValidateDataInput, ctx: ToolContext) -> dict:
    path = _sandbox_path(ctx, args.file_path)
    schema = _load_schema(ctx, args.schema_name)
    raw = _read_file(ctx, path)
    header, rows = _parse_csv(raw)
    valid, errors, missing, extra = _validate_rows(header, rows, schema)
    total = len(rows)
    rejected = total - len(valid)
    return {
        "ok": rejected == 0 and not missing,
        "file_path": _file_key(ctx, path),
        "schema_name": args.schema_name,
        "file_hash": _sha256(raw),
        "total_rows": total,
        "valid_rows": len(valid),
        "rejected_rows": rejected,
        "rejected_pct": round(100 * rejected / total, 2) if total else 0.0,
        "missing_columns": missing,
        "extra_columns": extra,
        "errors": errors[:MAX_LISTED_ITEMS],
        "errors_truncated": max(0, len(errors) - MAX_LISTED_ITEMS),
    }


# ---------------------------------------------------------------------------
# Tool 4: load_to_db (SIDE EFFECT)
# ---------------------------------------------------------------------------


class LoadToDbInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str = CsvPath
    table: Literal["sales"]  # table allowlist
    # Idempotency key. Note: there is NO "approved" field; approval comes from the session.
    batch_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class LoadToDbOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str
    batch_id: str
    file_hash: str
    rows_loaded: int = Field(ge=0)
    rows_verified: int = Field(ge=0)
    rows_skipped_invalid: int = Field(ge=0)
    columns_ignored: list[str]


def _check_load(args: LoadToDbInput, ctx: ToolContext) -> None:
    path = _sandbox_path(ctx, args.file_path)
    record = ctx.validations.get(_file_key(ctx, path))
    if record is None or record.get("schema_name") != TABLE_SCHEMAS[args.table]:
        raise PermanentError("not_validated",
                             "run validate_data on this file with the table's schema first")


def _exec_load(args: LoadToDbInput, ctx: ToolContext) -> dict:
    path = _sandbox_path(ctx, args.file_path)
    record = ctx.validations[_file_key(ctx, path)]
    raw = _read_file(ctx, path)
    file_hash = _sha256(raw)
    if file_hash != record["file_hash"]:
        raise PermanentError("not_validated", "file changed since validation; validate it again")
    approved = args.batch_id in ctx.approved_batches

    tx = ctx.db.begin()  # a transient db_connection_error here means nothing was written
    try:
        # 1. Idempotency: the same batch or the same file content is loaded only once.
        if (ctx.db.count(tx, "load_log", {"batch_id": args.batch_id})
                or ctx.db.count(tx, "load_log", {"file_hash": file_hash})):
            raise PermanentError("duplicate_batch", "this batch_id or file was already loaded")

        # 2. Schema match. Missing required columns can never be loaded.
        schema = _load_schema(ctx, TABLE_SCHEMAS[args.table])
        header, rows = _parse_csv(raw)
        valid, _errors, missing, extra = _validate_rows(header, rows, schema)
        if missing:
            raise PermanentError("schema_mismatch", "file is missing required table columns",
                                 {"missing_columns": missing})
        if extra and not approved:
            raise PermanentError("approval_required",
                                 "file columns differ from the table; a human must approve this batch",
                                 {"reason": "schema_mismatch", "extra_columns": extra})

        # 3. Quality gate, using the recorded validation numbers (not the model's).
        if record["rejected_pct"] > APPROVAL_THRESHOLD_PCT and not approved:
            raise PermanentError("approval_required",
                                 f"{record['rejected_pct']}% of rows were rejected "
                                 f"(limit {APPROVAL_THRESHOLD_PCT}%); a human must approve",
                                 {"reason": "rejected_over_10pct",
                                  "rejected_pct": record["rejected_pct"]})

        # 4. Insert only the valid rows (extra columns dropped), then verify the count.
        table_cols = schema["columns"].keys()
        to_insert = [{**{c: rows[i][c] for c in table_cols}, "batch_id": args.batch_id}
                     for i in valid]
        ctx.db.insert(tx, args.table, to_insert)
        verified = ctx.db.count(tx, args.table, {"batch_id": args.batch_id})
        if verified != len(to_insert):
            raise PermanentError("row_count_mismatch",
                                 f"inserted {len(to_insert)} rows but counted {verified}")
        ctx.db.insert(tx, "load_log", [{
            "batch_id": args.batch_id, "file_hash": file_hash,
            "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows_loaded": len(to_insert), "rows_verified": verified}])
        ctx.db.commit(tx)
    except BaseException:
        ctx.db.rollback(tx)  # all or nothing
        raise
    return {"table": args.table, "batch_id": args.batch_id, "file_hash": file_hash,
            "rows_loaded": len(to_insert), "rows_verified": verified,
            "rows_skipped_invalid": len(rows) - len(valid), "columns_ignored": extra}


# ---------------------------------------------------------------------------
# Registry (the tool allowlist) and contracts
# ---------------------------------------------------------------------------

READ_RETRY_ON = frozenset({"timeout", "rate_limited", "unavailable"})


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    execute: Callable[[Any, ToolContext], dict]
    permission: Callable[[Any, ToolContext], None]
    side_effect: bool
    timeout_s: float
    max_retries: int
    retry_on: frozenset            # transient error types that are safe to retry
    pre_check: Optional[Callable[[dict], None]] = None


REGISTRY: dict[str, ToolSpec] = {
    "profile_file": ToolSpec(
        name="profile_file",
        description=(
            "Read-only profile of a CSV or Parquet file in data/ or work/: columns, inferred "
            "type per column, % missing values, number of duplicate rows, and a few sample rows. "
            "Use it FIRST, before deciding on any transform. "
            "Do NOT use it to change data or to check a file against a schema."),
        input_model=ProfileFileInput, output_model=ProfileFileOutput,
        execute=_exec_profile, permission=_check_profile,
        side_effect=False, timeout_s=5.0, max_retries=2, retry_on=READ_RETRY_ON),
    "apply_transform": ToolSpec(
        name="apply_transform",
        description=(
            "Apply ONE allowlisted cleaning operation (rename_column, cast_type, "
            "drop_duplicates, fill_missing, drop_missing, strip_whitespace, mask_pii) to a CSV or "
            "Parquet file and write the result to a NEW intermediate CSV file in work/. The "
            "source file is never modified. Use it after profile_file, one operation per call. "
            "Do NOT use it to validate or load data, or for any other operation."),
        input_model=ApplyTransformInput, output_model=TransformOutput,
        execute=_exec_transform, permission=_check_transform, pre_check=_pre_check_transform,
        # Output name is deterministic, so re-running writes the same file: safe to retry.
        side_effect=False, timeout_s=10.0, max_retries=2, retry_on=READ_RETRY_ON),
    "validate_data": ToolSpec(
        name="validate_data",
        description=(
            "Read-only check of a CSV against a target schema from schemas/ (required columns, "
            "types, ISO dates, ranges, masked e-mails only, unique keys). Returns ok plus a "
            "list of errors with row numbers. Use it right before load_to_db. "
            "Do NOT use it to fix data; it changes nothing."),
        input_model=ValidateDataInput, output_model=ValidateDataOutput,
        execute=_exec_validate, permission=_check_validate,
        side_effect=False, timeout_s=5.0, max_retries=2, retry_on=READ_RETRY_ON),
    "load_to_db": ToolSpec(
        name="load_to_db",
        description=(
            "SIDE EFFECT: load the valid rows of a validated CSV into an allowlisted table in "
            "one transaction, then re-count the batch. Needs a validate_data result for the "
            "same unchanged file. Needs human approval if more than 10% of rows were rejected "
            "or the columns differ from the table. Use it once per file, with a new batch_id. "
            "Do NOT use it to fix data and never reuse a batch_id."),
        input_model=LoadToDbInput, output_model=LoadToDbOutput,
        execute=_exec_load, permission=_check_load,
        # As in the proposal: ONE extra attempt (max 2 attempts), then a controlled stop.
        # Only a connection error is retried: it happens before anything is written, and
        # the batch_id/file-hash guard blocks a second commit. A timeout is NOT retried,
        # because the timed-out write may still finish in its thread (lecture 2: never
        # blindly retry a side-effect call).
        side_effect=True, timeout_s=10.0, max_retries=1,
        retry_on=frozenset({"db_connection_error"})),
}


def contract(name: str) -> dict:
    """Explicit contract of one tool as JSON-serializable data."""
    spec = REGISTRY[name]
    return {"name": spec.name, "description": spec.description,
            "input_schema": spec.input_model.model_json_schema(),
            "output_schema": spec.output_model.model_json_schema()}


def contracts() -> list[dict]:
    return [contract(n) for n in REGISTRY]


# ---------------------------------------------------------------------------
# check() and run_tool()
# ---------------------------------------------------------------------------


def check(name: str, args: Any, ctx: ToolContext) -> tuple[ToolSpec, BaseModel]:
    """Allowlist + input validation + permission check. Runs BEFORE any execution.
    Raises PermanentError; never fixes a bad call silently."""
    if name not in REGISTRY or name not in ctx.allowed_tools:
        raise PermanentError("permission_denied",
                             f"tool '{_truncate(name, 40)}' is not allowed in this session")
    spec = REGISTRY[name]
    if not isinstance(args, dict):
        raise PermanentError("invalid_arguments", "arguments must be a JSON object")
    if spec.pre_check:
        spec.pre_check(args)
    try:
        parsed = spec.input_model.model_validate(args)
    except ValidationError as e:
        # Report which fields are wrong, without echoing the input values.
        problems = [{"field": ".".join(str(p) for p in x["loc"]) or "(root)", "problem": x["msg"]}
                    for x in e.errors()[:10]]
        raise PermanentError("invalid_arguments", "arguments failed validation",
                             {"problems": problems})
    spec.permission(parsed, ctx)
    return spec, parsed


def _call_with_timeout(spec: ToolSpec, parsed: BaseModel, ctx: ToolContext, timeout_s: float):
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(spec.execute, parsed, ctx)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeout:
        raise TransientError("timeout", f"tool call exceeded {timeout_s}s")
    finally:
        # Don't wait for a stuck call. Python can't kill the thread; its result is discarded.
        executor.shutdown(wait=False, cancel_futures=True)


def max_attempts(spec: ToolSpec) -> int:
    """The tool's retry budget, from the REGISTRY: first attempt + allowed retries."""
    return 1 + spec.max_retries


def backoff_delay(ctx: ToolContext, attempt: int) -> float:
    """Wait after failed attempt number `attempt` (1, 2, ...): exponential backoff
    with jitter: base, 2*base, 4*base ... plus up to base/2."""
    return ctx.base_delay_s * 2 ** (attempt - 1) + ctx.rng.uniform(0, ctx.base_delay_s / 2)


def _execute_with_policy(spec: ToolSpec, parsed: BaseModel, ctx: ToolContext) -> tuple[dict, int]:
    """Execute with timeout and retry budget. Returns (result envelope, attempts)."""
    timeout_s = ctx.timeout_s_override or spec.timeout_s
    limit = max_attempts(spec)
    if ctx.max_attempts_override is not None:
        limit = max(1, min(limit, ctx.max_attempts_override))
    for attempt in range(1, limit + 1):
        try:
            data = _call_with_timeout(spec, parsed, ctx, timeout_s)
            try:
                out = spec.output_model.model_validate(data)
            except ValidationError:
                return err("bad_output", "tool returned data that does not match its output schema",
                           False), attempt
            return ok(out.model_dump(mode="json")), attempt
        except TransientError as e:
            safe_to_retry = e.type in spec.retry_on
            if not safe_to_retry or attempt == limit:
                return err(e.type, e.message, safe_to_retry, e.details), attempt
            ctx.sleep(backoff_delay(ctx, attempt))
        except PermanentError as e:
            return err(e.type, e.message, False, e.details), attempt
        except Exception:
            # Unexpected bug: report a generic error, no stack trace to the model.
            return err("internal_error", "unexpected tool failure", False), attempt
    raise AssertionError("unreachable")


def run_tool(name: str, args: Any, ctx: ToolContext, step: int = 0,
             trace: Optional[list] = None) -> dict:
    """The single entry point for executing a tool requested by the model.
    Appends one log entry to `trace` (if given) and returns ok(...) or err(...)."""
    start = time.perf_counter()
    try:
        spec, parsed = check(name, args, ctx)
    except ToolError as e:
        result, attempts, decision = err(e.type, e.message, False, e.details), 0, "rejected"
    else:
        result, attempts = _execute_with_policy(spec, parsed, ctx)
        decision = "executed"
    if trace is not None:
        args_json = json.dumps(args, default=str)
        trace.append({
            "step": step,
            "tool": _truncate(name, 40),
            "args": args if len(args_json) <= 500 else "(truncated)",
            "decision": decision,
            "attempts": attempts,
            "status": result["status"],
            "error_type": result.get("error", {}).get("type"),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        })
    return result
