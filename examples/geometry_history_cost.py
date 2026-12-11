"""Measure fixed-record history persistence only; no fit or target is executed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter


def run_case(directory: Path, count: int) -> dict[str, int | float]:
    """Compare actual append/snapshot and legacy prefix writes on equal records."""
    directory.mkdir(parents=True, exist_ok=False)
    record = {
        "parameters": [0.1] * 23,
        "objective": 1.0,
        "gradient": [0.2] * 23,
        "gradient_error": None,
    }
    history = [record] * count
    line = json.dumps(record, allow_nan=False) + "\n"
    started = perf_counter()
    for _ in history:
        with (directory / "calls.jsonl").open("a") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
    snapshot = json.dumps(history, indent=2, allow_nan=False)
    (directory / "calls.json").write_text(snapshot)
    append_seconds = perf_counter() - started
    started = perf_counter()
    prefix_bytes = 0
    for i in range(count):
        prefix = json.dumps(history[: i + 1], indent=2, allow_nan=False)
        (directory / "legacy-calls.json").write_text(prefix)
        prefix_bytes += len(prefix.encode())
    return {
        "records": count,
        "append_plus_snapshot_bytes": len(line.encode()) * count
        + len(snapshot.encode()),
        "legacy_prefix_bytes": prefix_bytes,
        "append_seconds": append_seconds,
        "legacy_seconds": perf_counter() - started,
    }


def main() -> None:
    """Retain complete microbenchmark artifacts in a fresh caller-owned directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    cases = [run_case(args.directory / str(n), n) for n in (100, 200, 400)]
    report = {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "cases": cases,
        "scope": (
            "single synthetic fixed-record I/O runs; append fsyncs each record; "
            "legacy closes each write; no precision or resource qualification"
        ),
    }
    (args.directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
