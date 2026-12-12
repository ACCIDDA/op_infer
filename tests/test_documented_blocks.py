"""Execute actual complete guide blocks and classify every contextual fragment."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _blocks(page: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(), re.DOTALL)


def test_tutorial_inventory_is_current() -> None:
    """New, removed or changed blocks require an explicit execution decision."""
    inventory = json.loads((ROOT / "scripts/tutorial_inventory.json").read_text())
    actual = {
        (str(page.relative_to(ROOT)), index): hashlib.sha256(block.encode()).hexdigest()
        for page in (ROOT / "docs").rglob("*.md")
        for index, block in enumerate(_blocks(str(page.relative_to(ROOT))))
    }
    recorded = {(r["page"], r["block"]): r["sha256"] for r in inventory["blocks"]}
    assert actual == recorded
    for row in inventory["blocks"]:
        assert row["scope"]
        assert (ROOT / row["executed_by"]).is_file()
        assert row["test"] in {
            node.name
            for node in ast.walk(ast.parse((ROOT / row["executed_by"]).read_text()))
            if isinstance(node, ast.FunctionDef)
        }
        ast.parse(_blocks(row["page"])[row["block"]])
        if row["mode"] == "context":
            assert "Contextual fragment:" in (ROOT / row["page"]).read_text()


@pytest.mark.parametrize("mode", ["core", "study"])
def test_complete_core_guide_blocks(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run literal complete blocks in page order, retaining their shared namespace."""
    if mode == "study":
        pytest.importorskip("trade_study")
    inventory = json.loads((ROOT / "scripts/tutorial_inventory.json").read_text())
    namespaces: dict[str, dict[str, Any]] = {}
    monkeypatch.chdir(tmp_path)
    for row in inventory["blocks"]:
        if row["mode"] != mode:
            continue
        page = row["page"]
        namespace = namespaces.setdefault(page, {})
        block = _blocks(page)[row["block"]]
        exec(compile(block, page, "exec"), namespace)  # noqa: S102
    if mode == "core":
        assert np.isfinite(namespaces["docs/ar1-observations.md"]["joint_log_density"])
        assert namespaces["docs/hierarchical-priors.md"]["rates"].shape == (20,)
        assert namespaces["docs/statistical-models.md"]["parameters"]["rate"].shape == (
            16,
        )
        quantity = namespaces["docs/data-sensitivity.md"]["quantity"]
        assert quantity.value({"theta": 3.0}, [1.0]) == 2.0
    else:
        assert namespaces["docs/coverage-planning.md"]["plan"] is not None
        assert namespaces["docs/ensemble-calibration.md"]["report"]["n_members"] == 3
