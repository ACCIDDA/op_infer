"""Guard source inventory, published information examples and rendered contracts."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import griffe
import numpy as np
import pytest

from op_infer.geometry import GaussianInformation
from scripts.api_surface import discover
from scripts.check_api_reference import check_render, check_surface

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture

ROOT = Path(__file__).resolve().parents[1]


def test_source_surface_and_workflow_paths() -> None:
    """Every supported export/field/method has a deliberate source/test mapping."""
    assert not check_surface(ROOT)
    rows = json.loads((ROOT / "scripts/api_inventory.json").read_text())["entries"]
    assert len(rows) == len({row["import"] for row in rows})
    for row in rows:
        assert row["workflows"]
        assert row["executed_by"]
        assert row["scope"]
        assert all(
            (ROOT / path).is_file() for path in row["workflows"] + row["executed_by"]
        )


@pytest.mark.parametrize(
    "declaration",
    [
        "\nclass UndocumentedRecord:\n    value: int\n",
        "\n    new_field: int = 1\n",
        "\n    def new_method(self) -> int:\n        return 1\n",
    ],
)
def test_uncovered_export_field_or_method_fails(
    tmp_path: Path, declaration: str
) -> None:
    """An actual changed source tree cannot silently inherit a stale inventory."""
    shutil.copytree(ROOT / "src", tmp_path / "src")
    (tmp_path / "scripts").mkdir()
    shutil.copyfile(
        ROOT / "scripts/api_inventory.json", tmp_path / "scripts/api_inventory.json"
    )
    path = tmp_path / "src/op_infer/geometry.py"
    source = path.read_text()
    if declaration.startswith("\nclass"):
        # geometry has explicit __all__; the new public module lacks that list.
        (tmp_path / "src/op_infer/uncovered.py").write_text(declaration)
    else:
        source = source.replace(
            "    max_parameters: int = 128",
            declaration + "\n    max_parameters: int = 128",
        )
        path.write_text(source)
    assert check_surface(tmp_path) == ["Public API inventory differs"]


def _blocks(path: str) -> list[str]:
    """Extract complete Python blocks from the actual published source."""
    return re.findall(r"```python\n(.*?)```", (ROOT / path).read_text(), re.DOTALL)


def test_published_information_guide(capsys: CaptureFixture[str]) -> None:
    """Execute the real guide and compare its stated matrix/count output."""
    blocks = _blocks("docs/identifiability.md")
    assert len(blocks) == 1
    namespace: dict[str, object] = {}
    exec(compile(blocks[0], "docs/identifiability.md", "exec"), namespace)  # noqa: S102
    assert capsys.readouterr().out == "[[0.5, 0.0], [0.0, 0.5]]\n2 2\n"
    information = namespace["information"]
    assert isinstance(information, GaussianInformation)
    assert isinstance(information.matrix, np.ndarray)
    np.testing.assert_array_equal(information.matrix, np.eye(2) / 2)


def test_published_default_constants() -> None:
    """Read shared constants through the real reference block without mutation."""
    blocks = _blocks("docs/api.md")
    assert len(blocks) == 1
    exec(compile(blocks[0], "docs/api.md", "exec"), {})  # noqa: S102


def test_geometry_record_attributes_cover_actual_layout() -> None:
    """Every geometry field, including the inherited schema, has explicit prose."""
    model = griffe.load("op_infer.geometry", search_paths=[str(ROOT / "src")])
    for row in discover(ROOT):
        if not str(row["import"]).startswith("op_infer.geometry.") or not row["fields"]:
            continue
        obj = model.members[str(row["import"]).rsplit(".", 1)[1]]
        assert obj.docstring is not None
        fields = [
            item.name
            for section in obj.docstring.parse("google")
            if section.kind.value == "attributes"
            for item in section.value
        ]
        assert sorted(fields) == row["fields"], row["import"]


def test_render_guard_rejects_missing_stale_and_private(tmp_path: Path) -> None:
    """A minimal real-layout fixture tests each rendered-reference failure mode."""
    (tmp_path / "scripts").mkdir()
    shutil.copytree(ROOT / "src", tmp_path / "src")
    row = {
        "import": "op_infer.geometry.InformationLimits",
        "reference": "api/index.html#op_infer.geometry.InformationLimits",
        "owned_methods": [],
    }
    (tmp_path / "scripts/api_inventory.json").write_text(json.dumps({"entries": [row]}))
    page = tmp_path / "site/api/index.html"
    page.parent.mkdir(parents=True)
    page.write_text('<h2 id="op_infer.geometry.InformationLimits"></h2>')
    findings = check_render(tmp_path, tmp_path / "site")
    assert "Stale field description: InformationLimits.max_parameters" in findings
    page.write_text('<h2 id="op_infer.geometry._private"></h2>')
    findings = check_render(tmp_path, tmp_path / "site")
    assert "Missing reference: op_infer.geometry.InformationLimits" in findings
    assert "Private reference: op_infer.geometry._private" in findings
    row["owned_methods"] = ["missing_method"]
    (tmp_path / "scripts/api_inventory.json").write_text(json.dumps({"entries": [row]}))
    page.write_text('<h2 id="op_infer.geometry.InformationLimits"></h2>')
    assert (
        "Missing reference: op_infer.geometry.InformationLimits.missing_method"
        in check_render(tmp_path, tmp_path / "site")
    )
