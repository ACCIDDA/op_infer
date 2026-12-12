"""Validate external record contracts without changing runtime source hashes."""

from __future__ import annotations

import html
import json
import re
from typing import TYPE_CHECKING

import griffe

from scripts.api_surface import discover

if TYPE_CHECKING:
    from pathlib import Path


def check_notes(root: Path, site: Path | None = None) -> list[str]:
    """Check canonical field layouts and, when supplied, actual rendered tables.

    Args:
        root: Source checkout containing the contract manifest.
        site: Built MkDocs output, or None for source-only verification.

    Returns:
        Missing, changed or stale record-field contract findings.
    """
    path = root / "scripts/api_record_contracts.json"
    if not path.exists():
        return []
    manifest = json.loads(path.read_text())
    contracts = manifest["records"]
    operations = manifest.get("operations", {})
    layouts = {row["definition"]: row["fields"] for row in discover(root)}
    provider = _provider_layouts(root)
    layouts.update(provider)
    layouts.update(_operation_layouts(root, operations))
    contracts = {**contracts, **operations}
    errors = []
    expected_provider = {
        name for name in contracts if name.startswith("flepimop2.process.op_infer.")
    }
    if provider and set(provider) != expected_provider:
        errors.append("Provider export inventory differs")
    for definition, contract in contracts.items():
        expected_fields = contract.get("parameters", sorted(contract["fields"]))
        if expected_fields != layouts.get(definition):
            errors.append(f"Record contract layout differs: {definition}")
        if site is None:
            continue
        page, anchor = contract["reference"].split("#")
        output = site / page
        if not output.exists():
            errors.append(f"Missing record contract page: {page}")
            continue
        rendered = output.read_text()
        errors.extend(_provider_render_errors(definition, rendered))
        marker = f'id="{anchor}"'
        if marker not in rendered:
            errors.append(f"Missing record contract: {definition}")
            continue
        section = re.split(r"<h2\b", rendered.split(marker, 1)[1], maxsplit=1)[0]
        rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", section, re.DOTALL)
        normalized = [
            " ".join(html.unescape(re.sub(r"<[^>]+>", " ", row)).split())
            for row in rows
        ]
        for field, description in contract["fields"].items():
            expected = f"{field} {description}"
            if expected not in normalized:
                errors.append(f"Stale record contract: {definition}.{field}")
    return errors


def _provider_layouts(root: Path) -> dict[str, list[str]]:
    """Resolve only the explicitly exported provider records without importing them."""
    provider = (
        griffe.load(
            "flepimop2.process.op_infer",
            search_paths=[str(root / "flepimop2-op_infer/src")],
        )
        if (root / "flepimop2-op_infer").exists()
        else None
    )
    layouts: dict[str, list[str]] = {}
    if provider is not None:
        for name in provider.exports or ():
            obj = provider.members[str(name)]
            layouts["flepimop2.process.op_infer." + str(name)] = sorted(
                field
                for field, member in obj.members.items()
                if member.is_attribute
                and not field.startswith("_")
                and field != "model_config"
            )
            layouts["flepimop2.process.op_infer." + str(name)].extend(
                "method:" + member_name
                for member_name, member in obj.members.items()
                if member.is_function and not member_name.startswith("_")
            )
    return layouts


def _operation_layouts(
    root: Path, operations: dict[str, object]
) -> dict[str, list[str]]:
    """Require all documented operation parameters to match actual signatures."""
    if not operations:
        return {}
    model = griffe.load("op_infer", search_paths=[str(root / "src")])
    return {
        definition: sorted(
            parameter.name
            for parameter in model.get_member(
                definition.removeprefix("op_infer.")
            ).parameters
            if parameter.name != "self"
        )
        for definition in operations
    }


def _provider_render_errors(definition: str, rendered: str) -> list[str]:
    """Reject a missing provider definition or an exposed private lifecycle member."""
    if not definition.startswith("flepimop2.process.op_infer."):
        return []
    errors = []
    if f'id="{definition}"' not in rendered:
        errors.append(f"Missing provider reference: {definition}")
    errors.extend(
        f"Private provider reference: {anchor}"
        for anchor in re.findall(r'id="([^"]+)"', rendered)
        if anchor.startswith("flepimop2.process.op_infer.")
        and any(part.startswith("_") for part in anchor.split("."))
    )
    return errors
