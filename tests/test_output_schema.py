"""Tests for research/experiments/output_schema.py.

The validator tests build small batches of their own, so they run wherever the
source distribution is unpacked. Only the check over the real batch data skips
when ``results_v2`` is not shipped.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("jsonschema")

from research.experiments import output_schema  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "research/experiments/results_v2"
BATCH_NAME = re.compile(r"\d{8}_\d{6}")
BATCHES = (
    sorted(path for path in RESULTS.iterdir() if path.is_dir() and BATCH_NAME.fullmatch(path.name))
    if RESULTS.is_dir()
    else []
)
requires_batch = pytest.mark.skipif(
    not BATCHES, reason="results_v2 fixtures are not shipped in the source distribution"
)


def trial_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "run_id": 0,
        "framework": "autogen",
        "task": "tool_use",
        "failure_type": "none",
        "batch_id": "20261214_010101",
        "status": "completed",
        "success": True,
        "latency_ms": 12.5,
        "output": "the answer",
        "exception_type": "",
        "exception_msg": "",
        "recovered": False,
        "recovery_latency_ms": 0.0,
        "recovery_output": "",
        "tool_call_count": 2,
        "injector_calls": 0,
        "injector_injections": 0,
        "grade_score": 1.0,
        "grade_correct": True,
        "grade_keywords_matched": "answer",
        "expected_answer": "answer",
        "input_text": "question",
        "prompt_index": 0,
        "failure_category": "none",
    }
    row.update(overrides)
    return row


def summary_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "framework": "autogen",
        "task": "tool_use",
        "failure_type": "none",
        "n_runs": 3,
        "n_planned": 3,
        "n_executed": 3,
        "n_skipped": 0,
        "condition_complete": True,
        "failure_rate": 0.0,
        "n_failures": 0,
        "n_successes": 3,
        "recovery_rate": 0.0,
        "mttr_ms": 0.0,
        "mean_latency_ms": 12.5,
        "p50_latency_ms": 12.5,
        "p90_latency_ms": 12.5,
        "p99_latency_ms": 12.5,
        "max_latency_ms": 12.5,
        "n_correct": 3,
        "total_tool_calls": 6,
        "total_injections": 0,
    }
    row.update(overrides)
    return row


def metadata_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "timestamp_utc": "2026-12-14T01:01:01Z",
        "batch_dir": "20261214_010101",
        "model": "llama3.2:3b",
        "ollama_version": "0.5.0",
        "model_digest": "sha256:abc",
        "frameworks": ["autogen"],
        "n_runs_per_condition": 3,
        "seed": 42,
        "injection_probability": 0.5,
        "failure_types": ["none"],
        "python_version": "3.12.0",
        "platform": "Linux",
        "cpu": "test cpu",
        "ram_gb": 8.0,
        "git_hash": "abcdef1",
        "git_dirty": False,
        "package_versions": {"agentprobe-toolkit": "0.1.0"},
    }
    row.update(overrides)
    return row


def synthetic_batch(tmp_path: Path, name: str = "20261214_010101") -> Path:
    batch = tmp_path / name
    batch.mkdir()
    (batch / "experiment_metadata.json").write_text(json.dumps(metadata_row()))
    (batch / "combined_summary.json").write_text(json.dumps([summary_row()]))
    (batch / "autogen_tool_use_none.json").write_text(
        json.dumps([trial_row(run_id=index) for index in range(3)])
    )
    return batch


def test_a_synthetic_batch_validates(tmp_path: Path) -> None:
    report = output_schema.validate_batch_dir(synthetic_batch(tmp_path))
    assert report
    assert {name: errors for name, errors in report.items() if errors} == {}


def test_a_trial_missing_a_field_names_the_property() -> None:
    row = trial_row()
    row.pop("latency_ms")
    errors = output_schema.validate_document("trial_record", row)
    assert any("'latency_ms' is a required property" in error for error in errors), errors


def test_a_broken_row_is_reported_with_its_index(tmp_path: Path) -> None:
    batch = synthetic_batch(tmp_path)
    path = batch / "autogen_tool_use_none.json"
    rows = json.loads(path.read_text())
    rows[2] = dict(rows[2], status="half-done")
    path.write_text(json.dumps(rows))

    errors = output_schema.validate_batch_dir(batch)[path.name]
    assert len(errors) == 1
    assert errors[0].startswith("[2] $.status:")


def test_a_batch_missing_its_metadata_is_reported(tmp_path: Path) -> None:
    batch = synthetic_batch(tmp_path)
    (batch / "experiment_metadata.json").unlink()
    assert output_schema.validate_batch_dir(batch)["experiment_metadata.json"] == [
        "$: file is missing"
    ]


def test_kw_pass_rate_is_optional(tmp_path: Path) -> None:
    batch = synthetic_batch(tmp_path)
    (batch / "combined_summary.json").write_text(json.dumps([summary_row()]))
    assert output_schema.validate_batch_dir(batch)["combined_summary.json"] == []


@pytest.mark.parametrize("value", ["high", 1.5, None])
def test_kw_pass_rate_is_validated_when_present(tmp_path: Path, value: object) -> None:
    batch = synthetic_batch(tmp_path)
    (batch / "combined_summary.json").write_text(json.dumps([summary_row(kw_pass_rate=value)]))
    errors = output_schema.validate_batch_dir(batch)["combined_summary.json"]
    assert any("kw_pass_rate" in error for error in errors), errors


@pytest.mark.parametrize(
    "schema_name", ["trial_record", "experiment_metadata", "condition_summary"]
)
@pytest.mark.parametrize("document", [None, 42, [None]])
def test_an_object_schema_refuses_a_value_that_is_not_an_object(
    schema_name: str, document: object
) -> None:
    errors = output_schema.validate_document(schema_name, document)
    assert any("is not of type 'object'" in error for error in errors), errors


def test_a_condition_file_holding_an_object_is_reported(tmp_path: Path) -> None:
    batch = synthetic_batch(tmp_path)
    (batch / "autogen_tool_use_none.json").write_text(json.dumps({}))
    assert output_schema.validate_batch_dir(batch)["autogen_tool_use_none.json"] == [
        "$: expected an array of records"
    ]


def test_bookkeeping_files_are_not_read_as_condition_files(tmp_path: Path) -> None:
    batch = synthetic_batch(tmp_path)
    for name in ("manifest.json", "checkpoint.json", "audit_derived_analysis.json"):
        (batch / name).write_text(json.dumps({"written_by": "the runner"}))
    report = output_schema.validate_batch_dir(batch)
    assert set(report) == {
        "experiment_metadata.json",
        "combined_summary.json",
        "autogen_tool_use_none.json",
    }


def test_an_unknown_schema_is_refused() -> None:
    with pytest.raises(output_schema.UnknownSchemaError):
        output_schema.load_schema("not_a_schema")


@requires_batch
@pytest.mark.parametrize("batch", BATCHES, ids=[path.name for path in BATCHES])
def test_every_batch_in_results_v2_validates(batch: Path) -> None:
    report = output_schema.validate_batch_dir(batch)
    assert report
    assert {name: errors for name, errors in report.items() if errors} == {}
