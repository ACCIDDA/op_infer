"""Check core citation metadata against the prepared distribution."""

import tomllib
from pathlib import Path

import yaml


def main() -> None:
    """Require exact version, authors, license and release URL."""
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    citation = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    matches = (
        citation["version"] == project["version"]
        and citation["license"] == "MIT"
        and citation["repository-artifact"].endswith("/v" + project["version"])
        and len(citation["authors"]) == len(project["authors"])
        and "date-released" in citation
    )
    if not matches:
        msg = "Citation does not match core release metadata."
        raise SystemExit(msg)
    for author, credited in zip(project["authors"], citation["authors"], strict=True):
        if author["name"] != credited["given-names"] + " " + credited["family-names"]:
            msg = "Citation author does not match distribution metadata."
            raise SystemExit(msg)
    print("Core citation matches release metadata.")


if __name__ == "__main__":
    main()
