"""Build one release unit and check its installed wheel in isolation."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.release_validate import (
    validate_provider_dependencies,
    validate_release_version,
)
from scripts.validate_core_artifacts import validate_core_artifacts


def main() -> None:
    """Build and inspect artifacts, then run installed-package checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("core", "provider"), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    scope = args.scope
    version = validate_release_version(scope)
    if scope == "provider":
        validate_provider_dependencies(version)
    if scope == "provider":
        # The initial provider preflight must work before the core exists on PyPI.
        subprocess.run(
            [sys.executable, "-m", "scripts.build_release", "--scope", "core"],
            cwd=root,
            check=True,
        )
    source = root if scope == "core" else root / "flepimop2-op_infer"
    output = root / "release-dist" / scope
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(output), str(source)],
        check=True,
    )
    distribution = "op_infer" if scope == "core" else "flepimop2_op_infer"
    artifacts = [
        output / f"{distribution}-{version}-py3-none-any.whl",
        output / f"{distribution}-{version}.tar.gz",
    ]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "twine",
            "check",
            "--strict",
            *(str(path) for path in artifacts),
        ],
        check=True,
    )
    if scope == "core":
        validate_core_artifacts(artifacts)
    with tempfile.TemporaryDirectory(prefix="op-infer-installed-") as directory:
        clean = Path(directory)
        python = clean / "venv" / "bin" / "python"
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, str(clean / "venv")], check=True
        )
        command = [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--find-links",
            str(root / "release-dist" / "core"),
            str(artifacts[0]),
            "pytest",
        ]
        subprocess.run(command, check=True)
        module = "op_infer" if scope == "core" else "flepimop2.process.op_infer"
        subprocess.run([str(python), "-c", f"import {module}"], cwd=clean, check=True)
        if scope == "core":
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "pytest",
                    "--pyargs",
                    "op_infer",
                    "--doctest-modules",
                    "-q",
                ],
                cwd=clean,
                check=True,
            )
        else:
            shutil.copytree(source / "tests", clean / "tests")
            shutil.copyfile(
                root / "docs/provider.md", clean / "tests/provider-guide.md"
            )
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "pytest",
                    "--import-mode=prepend",
                    str(clean / "tests"),
                    "-q",
                ],
                cwd=clean,
                check=True,
            )


if __name__ == "__main__":
    main()
