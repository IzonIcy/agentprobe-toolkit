"""Validate the JSON a results_v2 batch writes against ``schemas/outputs.schema.json``.

A field that quietly disappears or changes type breaks the analysis scripts, so
this names the three shapes and checks a batch. Every ``<framework>_<task>_<failure_type>.json``
in the directory is a condition file and must hold an array of rows, so a file whose
content is an object is reported instead of skipped:

    python3 research/experiments/output_schema.py <results_v2 batch directory>

The checker needs ``jsonschema``, which the ``research`` extra installs; the import
happens when a check runs, not when the module loads.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("schemas") / "outputs.schema.json"
METADATA_FILE = "experiment_metadata.json"
SUMMARY_FILE = "combined_summary.json"

#: The runner names a batch ``YYYYMMDD_HHMMSS``. Other folders under results_v2 hold
#: diagnostics or qualification runs and are checked only for the files they have.
BATCH_DIR_NAME = re.compile(r"\d{8}_\d{6}")

#: A condition file is ``<framework>_<task>_<failure_type>.json``, which is at least
#: three underscore-separated parts. Bookkeeping files (``checkpoint.json``,
#: ``manifest.json``, a derived-analysis audit) are named without the framework
#: prefix, so the name alone says which files hold condition rows.
CONDITION_FILE_NAME = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9-]*(?:_[A-Za-z0-9][A-Za-z0-9-]*){2,}\.json$"
)


class UnknownSchemaError(KeyError):
    pass


class ValidationUnavailableError(RuntimeError):
    pass


@cache
def _definitions() -> dict[str, Any]:
    with open(SCHEMA_PATH, encoding="utf-8") as handle:
        return json.load(handle)["$defs"]


def load_schema(name: str) -> dict[str, Any]:
    definitions = _definitions()
    if name not in definitions:
        raise UnknownSchemaError(f"unknown schema {name!r}; known: {sorted(definitions)}")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$ref": f"#/$defs/{name}",
        "$defs": definitions,
    }


def _validator(name: str) -> Any:
    try:
        import jsonschema
    except ModuleNotFoundError as error:  # pragma: no cover - the tests skip without it
        raise ValidationUnavailableError(
            "jsonschema is required to validate experiment outputs; "
            "install the research extra (pip install -e '.[research]')"
        ) from error
    return jsonschema.Draft202012Validator(load_schema(name))


def _location(path: Sequence[str | int]) -> str:
    return "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in path)


def validate_document(name: str, document: Any) -> list[str]:
    validator = _validator(name)
    errors = sorted(validator.iter_errors(document), key=lambda error: list(error.absolute_path))
    return [f"{_location(error.absolute_path)}: {error.message}" for error in errors]


def validate_batch_dir(batch_dir: Path | str) -> dict[str, list[str]]:
    """Return file name -> errors for one batch; every list of records is a condition file."""
    root = Path(batch_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"not a batch directory: {root}")
    is_batch = BATCH_DIR_NAME.fullmatch(root.name) is not None

    results: dict[str, list[str]] = {}
    for file_name, schema_name in (
        (METADATA_FILE, "experiment_metadata"),
        (SUMMARY_FILE, "combined_summary"),
    ):
        path = root / file_name
        if path.exists():
            results[file_name] = validate_document(schema_name, _read_json(path))
        elif is_batch:
            results[file_name] = ["$: file is missing"]

    frameworks = _frameworks(root)
    for path in sorted(root.glob("*.json")):
        if path.name in results or not _is_condition_file(path.name, frameworks):
            continue
        records = _read_json(path)
        if not isinstance(records, list):
            results[path.name] = ["$: expected an array of records"]
            continue
        errors: list[str] = []
        for index, record in enumerate(records):
            errors.extend(
                f"[{index}] {message}" for message in validate_document("trial_record", record)
            )
        results[path.name] = errors
    return results


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _frameworks(root: Path) -> set[str]:
    """The frameworks a batch's metadata names, to tell its rows from bookkeeping."""
    try:
        metadata = _read_json(root / METADATA_FILE)
    except (OSError, json.JSONDecodeError):
        return set()
    frameworks = metadata.get("frameworks") if isinstance(metadata, dict) else None
    if not isinstance(frameworks, list):
        return set()
    return {name for name in frameworks if isinstance(name, str) and name}


def _is_condition_file(file_name: str, frameworks: set[str]) -> bool:
    if CONDITION_FILE_NAME.fullmatch(file_name) is None:
        return False
    #: Bookkeeping files can also hold three underscore-separated parts; the first
    #: one names a framework only for a condition file.
    return not frameworks or file_name.split("_", 1)[0] in frameworks


def main(argv: Sequence[str] | None = None) -> int:
    """Check one batch directory and return a shell status, printing what failed."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: output_schema.py <results_v2 batch directory>")
        return 2
    try:
        report = validate_batch_dir(args[0])
    except (FileNotFoundError, ValidationUnavailableError) as error:
        print(error)
        return 2
    failed = {name: errors for name, errors in report.items() if errors}
    for name, errors in failed.items():
        print(f"{name}: {len(errors)} error(s)")
        for message in errors[:5]:
            print(f"  {message}")
    if not report:
        print("nothing to check: the directory holds no batch files")
        return 0
    print(f"{len(report) - len(failed)}/{len(report)} file(s) valid")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
