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
from scripts.check_api_reference import check_render, check_surface, check_workflows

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
    # The first one needs op_system and has its own test.
    assert len(blocks) == 2
    namespace: dict[str, object] = {}
    exec(compile(blocks[1], "docs/identifiability.md", "exec"), namespace)  # noqa: S102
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


@pytest.mark.parametrize("module", ["geometry", "integration", "integration_study"])
def test_record_attributes_cover_actual_layout(module: str) -> None:
    """Every audited record field, including inherited schema, has explicit prose."""
    model = griffe.load("op_infer." + module, search_paths=[str(ROOT / "src")])
    for row in discover(ROOT):
        if (
            not str(row["import"]).startswith("op_infer." + module + ".")
            or not row["fields"]
        ):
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


@pytest.mark.parametrize(
    ("module", "record", "field"),
    [
        ("geometry", "InformationLimits", "max_parameters"),
        ("integration", "UnitIntegrationResult", "draw_count"),
        ("integration_study", "CostSummary", "complete_seconds"),
    ],
)
def test_render_guard_rejects_missing_stale_and_private(
    tmp_path: Path, module: str, record: str, field: str
) -> None:
    """A minimal real-layout fixture tests each rendered-reference failure mode."""
    (tmp_path / "scripts").mkdir()
    shutil.copytree(ROOT / "src", tmp_path / "src")
    row = {
        "import": f"op_infer.{module}.{record}",
        "reference": f"api/index.html#op_infer.{module}.{record}",
        "owned_methods": [],
    }
    (tmp_path / "scripts/api_inventory.json").write_text(json.dumps({"entries": [row]}))
    page = tmp_path / "site/api/index.html"
    page.parent.mkdir(parents=True)
    page.write_text(f'<h2 id="op_infer.{module}.{record}"></h2>')
    findings = check_render(tmp_path, tmp_path / "site")
    assert f"Stale field description: {record}.{field}" in findings
    page.write_text('<h2 id="op_infer.geometry._private"></h2>')
    findings = check_render(tmp_path, tmp_path / "site")
    assert f"Missing reference: op_infer.{module}.{record}" in findings
    assert "Private reference: op_infer.geometry._private" in findings
    row["owned_methods"] = ["missing_method"]
    (tmp_path / "scripts/api_inventory.json").write_text(json.dumps({"entries": [row]}))
    page.write_text(f'<h2 id="op_infer.{module}.{record}"></h2>')
    assert (
        f"Missing reference: op_infer.{module}.{record}.missing_method"
        in check_render(tmp_path, tmp_path / "site")
    )


def test_missing_public_execution_mapping_fails(tmp_path: Path) -> None:
    """A documented anchor cannot replace a missing actual consumer mapping."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "guide.md").write_text("Existing task guide")
    row = {"import": "op_infer.example", "workflows": ["guide.md"], "executed_by": []}
    manifest = tmp_path / "scripts/api_inventory.json"
    manifest.write_text(json.dumps({"entries": [row]}))
    assert check_workflows(tmp_path) == [
        "Missing public example: op_infer.example (executed_by)"
    ]
    row["executed_by"] = ["missing-test.py"]
    manifest.write_text(json.dumps({"entries": [row]}))
    assert check_workflows(tmp_path) == [
        "Missing public example: op_infer.example (executed_by)"
    ]
