"""Shared test fixtures. Everything here is a MOCK: no real files outside a
temporary sandbox, no real database, no network, no API key."""

import dataclasses
import random
import shutil
from pathlib import Path

import pytest

from src.tools import (LocalFileBackend, MockPostgres, ToolContext, record_from_validation,
                       run_tool)

REPO = Path(__file__).resolve().parent.parent


class SpyFileBackend(LocalFileBackend):
    """MOCK file backend that counts every call (to prove 'never executed')."""

    def __init__(self):
        self.calls = 0

    def read_bytes(self, path):
        self.calls += 1
        return super().read_bytes(path)

    def write_bytes(self, path, data):
        self.calls += 1
        return super().write_bytes(path, data)


class SpyDB(MockPostgres):
    """MOCK database that counts every call."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def begin(self):
        self.calls += 1
        return super().begin()

    def insert(self, tx, table, rows):
        self.calls += 1
        return super().insert(tx, table, rows)

    def select(self, tx, table, where=None):
        self.calls += 1
        return super().select(tx, table, where)


class SleepRecorder:
    """MOCK sleep: records the requested backoff delays instead of waiting."""

    def __init__(self):
        self.delays = []

    def __call__(self, seconds):
        self.delays.append(seconds)


@pytest.fixture
def sandbox(tmp_path):
    """A temporary sandbox with copies of the demo data and schema."""
    shutil.copytree(REPO / "data", tmp_path / "data")
    shutil.copytree(REPO / "schemas", tmp_path / "schemas")
    return tmp_path


@pytest.fixture
def make_ctx(sandbox):
    """Factory for a ToolContext with MOCK backends. Override any field by keyword."""

    def _make(**overrides):
        values = dict(user_id="u_demo", thread_id="t_demo", sandbox_root=sandbox,
                      files=SpyFileBackend(), db=SpyDB(), sleep=SleepRecorder(),
                      rng=random.Random(42), base_delay_s=0.01)
        values.update(overrides)
        return ToolContext(**values)

    return _make


CLEANING_STEPS = [
    ("strip_whitespace", {"column": "customer_id"}),
    ("strip_whitespace", {"column": "product"}),
    ("drop_duplicates", {}),
    ("cast_type", {"column": "date", "to": "date", "source_format": "%d/%m/%Y"}),
    ("mask_pii", {"column": "email", "kind": "email"}),
]


def clean(ctx, path, skip_mask=False):
    """Run the standard cleaning steps through run_tool and return the final path."""
    for op, params in CLEANING_STEPS:
        if skip_mask and op == "mask_pii":
            continue
        res = run_tool("apply_transform", {"input_path": path, "operation": op,
                                           "params": params}, ctx)
        assert res["status"] == "ok", res
        path = res["data"]["output_path"]
    return path


def validate_and_record(ctx, path, schema_name="sales"):
    """Validate, then return a NEW context holding the validation record.
    This mimics what the agent loop does with a ValidationRecorded event."""
    res = run_tool("validate_data", {"file_path": path, "schema_name": schema_name}, ctx)
    assert res["status"] == "ok", res
    record = record_from_validation(res["data"])
    new_ctx = dataclasses.replace(ctx, validations={**ctx.validations,
                                                    record["file_path"]: record})
    return res["data"], new_ctx
