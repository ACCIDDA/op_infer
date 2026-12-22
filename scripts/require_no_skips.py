"""Run a selected pytest qualification and fail if any case is skipped."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence


class _SkipCounter:
    """Collect skip reports without changing ordinary pytest behavior."""

    def __init__(self) -> None:
        self.skipped = 0

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Count skips during fixture setup and test calls."""
        if report.skipped:
            self.skipped += 1

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """Also refuse an optional module skipped during collection."""
        if report.skipped:
            self.skipped += 1


def main(args: Sequence[str]) -> int:
    """Require successful selected tests and no optional-backend skips."""
    counter = _SkipCounter()
    status = int(pytest.main(list(args), plugins=[counter]))
    if status != 0:
        return status
    if counter.skipped:
        sys.stderr.write(f"Qualification refused: {counter.skipped} test(s) skipped\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
