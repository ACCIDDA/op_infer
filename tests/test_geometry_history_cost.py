"""Check persistence benchmark accounting against its actual retained files."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable


def test_history_cost_matches_retained_artifacts(tmp_path: Path) -> None:
    """Byte accounting retains the final compatible snapshot without overwrites."""
    namespace = runpy.run_path(
        str(Path(__file__).parents[1] / "examples/geometry_history_cost.py")
    )
    run = cast("Callable[[Path, int], dict[str, int | float]]", namespace["run_case"])
    result = run(tmp_path / "case", 5)
    folder = tmp_path / "case"
    assert (
        result["append_plus_snapshot_bytes"]
        == (folder / "calls.jsonl").stat().st_size
        + (folder / "calls.json").stat().st_size
    )
    records = [
        json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines()
    ]
    assert records == json.loads((folder / "calls.json").read_text())
    assert len(records) == 5
    assert result["legacy_prefix_bytes"] > (folder / "legacy-calls.json").stat().st_size
