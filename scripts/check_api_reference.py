"""Check the reviewed API surface and the built public reference."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import griffe

from scripts.api_record_notes import check_notes
from scripts.api_surface import discover


def check_surface(root: Path) -> list[str]:
    """Reject exports, record layouts or owned methods missing from the inventory.

    Args:
        root: Source checkout containing the checked inventory.

    Returns:
        Explicit surface discrepancies; empty when source and inventory match.
    """
    entries = json.loads((root / "scripts/api_inventory.json").read_text())["entries"]
    keys = ("import", "definition", "fields", "owned_methods")
    recorded = [{key: row[key] for key in keys} for row in entries]
    return [] if discover(root) == recorded else ["Public API inventory differs"]


def check_workflows(root: Path) -> list[str]:
    """Require real source/test paths for every public example mapping.

    Args:
        root: Checkout containing the source-bound inventory.

    Returns:
        Missing execution or workflow findings; semantic mapping is reviewed separately.
    """
    entries = json.loads((root / "scripts/api_inventory.json").read_text())["entries"]
    return [
        f"Missing public example: {row['import']} ({kind})"
        for row in entries
        for kind in ("workflows", "executed_by")
        if not row.get(kind) or not all((root / path).is_file() for path in row[kind])
    ]


def check_render(root: Path, site: Path) -> list[str]:
    """Reject absent public objects/methods, stale record prose and private APIs.

    Args:
        root: Source checkout used to build the reference.
        site: Complete MkDocs output from that checkout.

    Returns:
        Reference findings. Unchecked record contracts remain under the wider audit;
        this guard does not declare all existing field prose complete.
    """
    entries = json.loads((root / "scripts/api_inventory.json").read_text())["entries"]
    errors: list[str] = []
    for row in entries:
        page, anchor = row["reference"].split("#")
        path = site / page
        if not path.is_file():
            errors.append(f"Missing page: {page}")
            continue
        rendered = path.read_text()
        names = [anchor] + [anchor + "." + name for name in row["owned_methods"]]
        errors.extend(
            f"Missing reference: {name}"
            for name in names
            if f'id="{name}"' not in rendered
        )
    path = site / "api/index.html"
    if not path.is_file():
        return errors
    rendered = path.read_text()
    errors.extend(
        f"Private reference: {anchor}"
        for anchor in re.findall(r'id="([^"]+)"', rendered)
        if anchor.startswith("op_infer.")
        and any(
            part.startswith("_") and part not in {"__call__", "__version__"}
            for part in anchor.split(".")
        )
    )
    model = griffe.load("op_infer", search_paths=[str(root / "src")])
    return errors + [
        error
        for module in sorted(
            {
                row.get("definition", row["import"])
                .removeprefix("op_infer.")
                .rsplit(".", 1)[0]
                for row in entries
                if row["import"].startswith("op_infer.")
                and row.get("definition", row["import"]).count(".") > 1
            }
        )
        for error in _record_errors(rendered, module, model.get_member(module))
    ]


def _record_errors(rendered: str, module: str, model: griffe.Object) -> list[str]:
    """Compare actual rendered class attributes with their source descriptions."""
    errors: list[str] = []
    for name, obj in model.members.items():
        if (
            name.startswith("_")
            or obj.is_alias
            or not obj.is_class
            or obj.docstring is None
        ):
            continue
        marker = f'id="op_infer.{module}.{name}"'
        if marker not in rendered:
            continue
        section = rendered.split(marker, 1)[1]
        section = re.split(
            r'id="op_infer\.' + re.escape(module) + r'\.[^.\"]+"',
            section,
            maxsplit=1,
        )[0]
        plain = _plain(section)
        for group in obj.docstring.parse("google"):
            if group.kind.value == "attributes":
                errors.extend(
                    f"Stale field description: {name}.{field.name}"
                    for field in group.value
                    if field.name not in plain or _plain(field.description) not in plain
                )
    return errors


def _plain(source: str) -> str:
    """Normalize rendered markup or source inline-code text for comparison."""
    return " ".join(
        html.unescape(re.sub(r"<[^>]+>", "", source)).replace("`", "").split()
    )


def main() -> None:
    """Fail the docs gate on a source or rendering discrepancy.

    Raises:
        SystemExit: A supported export/method or checked field contract differs.
    """
    root = Path(__file__).resolve().parents[1]
    errors = (
        check_surface(root)
        + check_workflows(root)
        + check_render(root, root / "site")
        + check_notes(root, root / "site")
    )
    if errors:
        raise SystemExit("\n".join(errors))
    print("Public export/method references and audited record field contracts verified")  # noqa: T201


if __name__ == "__main__":
    main()
