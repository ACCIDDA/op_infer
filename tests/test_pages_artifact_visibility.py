"""Exercise the actual inline Pages check independently of a tagged checkout."""

from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize(
    ("responses", "error", "calls"),
    [
        (["visible"], None, 1),
        (["missing", "visible"], None, 2),
        (["duplicate"], "ambiguous", 1),
        (["wrong_id"], "differs", 1),
        (["expired"], "in time", 10),
        (["empty"], "in time", 10),
        (["missing"], "in time", 10),
    ],
)
def test_actual_inline_artifact_check(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[str],
    error: str | None,
    calls: int,
) -> None:
    """Admit the exact upload and refuse incomplete or ambiguous metadata."""
    workflow = yaml.safe_load(
        (Path(__file__).parents[1] / ".github/workflows/docs-pages.yml").read_text()
    )
    step = next(
        row
        for row in workflow["jobs"]["deploy"]["steps"]
        if row.get("name") == "Wait for exact uploaded Pages artifact"
    )
    code = step["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    module = types.ModuleType("pages_check")
    # Execute the workflow's actual inline program, not a duplicate test helper.
    exec(compile(code, "docs-pages.yml:inline", "exec"), module.__dict__)  # noqa: S102
    for name, value in {
        "PAGES_ARTIFACT_ID": "123",
        "GITHUB_RUN_ID": "456",
        "GITHUB_REPOSITORY": "example/package",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/gh")
    observed: list[list[str]] = []

    def metadata(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        observed.append(args)
        state = responses[min(len(observed) - 1, len(responses) - 1)]
        row = {
            "id": 124 if state == "wrong_id" else 123,
            "name": "github-pages",
            "expired": state == "expired",
            "size_in_bytes": 0 if state == "empty" else 100,
        }
        rows = [] if state == "missing" else [row]
        if state == "duplicate":
            rows.append(dict(row))
        return subprocess.CompletedProcess(args, 0, json.dumps({"artifacts": rows}))

    monkeypatch.setattr(module.subprocess, "run", metadata)
    if error is None:
        module.main()
    else:
        with pytest.raises(RuntimeError, match=error):
            module.main()
    assert len(observed) == calls
    assert all(
        args
        == ["/usr/bin/gh", "api", "repos/example/package/actions/runs/456/artifacts"]
        for args in observed
    )
