"""Public metadata and deployment boundaries for the unreleased package."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_prepared_metadata_is_publishable_and_points_to_docs() -> None:
    """Initial release metadata is publishable while maturity remains explicit."""
    core = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    provider = tomllib.loads((ROOT / "flepimop2-op_infer/pyproject.toml").read_text())[
        "project"
    ]
    assert "Private :: Do Not Upload" not in core["classifiers"]
    assert "Private :: Do Not Upload" not in provider["classifiers"]
    assert core["urls"]["Documentation"] == "https://accidda.github.io/op_infer/"


def test_op_extra_uses_released_interface_floors() -> None:
    """A lowest-dependency install must contain both required OP interfaces."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["optional-dependencies"]["op"] == [
        "op_system>=0.10.0",
        "op_engine>=0.9.0",
    ]


def test_pages_workflow_deploys_docs_without_package_publication() -> None:
    """The Pages workflow may deploy documentation, never a distribution."""
    workflow = (ROOT / ".github/workflows/docs-pages.yml").read_text()
    assert "workflow_dispatch" in workflow
    assert re.search(r"push:\s+branches:\s+- 'main'", workflow)
    assert "contents: 'read'" in workflow
    assert "mkdocs build --strict" in workflow
    assert "scripts/docs_deploy.py" in workflow
    assert "exact versions are immutable" in workflow
    assert "path: 'versioned-site'" in workflow
    assert "pages: 'write'" in workflow
    assert "id-token: 'write'" in workflow
    forbidden = ("pypi", "uv publish", "twine", "gh release")
    assert not any(command in workflow.lower() for command in forbidden)


def test_sbi_extra_stays_at_the_qualified_checkpoint_boundary() -> None:
    """Installing the extra stays within the qualified old/new native boundaries."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["optional-dependencies"]["sbi"] == [
        "torch>=2.6",
        "sbi>=0.27.0,<=0.28.0",
    ]
    workflow = (ROOT / ".github/workflows/ci.yaml").read_text()
    native = workflow.split("  native-npe:", 1)[1].split("  sbc-execution:", 1)[0]
    assert "qualified sbi" in native
    assert "current-torch" in native
    assert "minimum-torch" in native
    assert native.count("uv pip install '.[sbi]'") == 2
