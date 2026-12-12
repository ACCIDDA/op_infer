"""Resolve the library-owned public surface for documentation maintenance."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import griffe


def discover(root: Path) -> list[dict[str, object]]:
    """Return source-bound exports, fields and library-owned methods.

    Args:
        root: Checkout containing src/op_infer.

    Returns:
        Sorted import paths and their canonical definitions, including public
        members inherited within op_infer. Generated/upstream helpers and
        Pydantic class configuration are excluded from the statistical fields.
    """
    source = root / "src"
    model = griffe.load("op_infer", search_paths=[str(source)])
    result: list[dict[str, object]] = []
    for path in sorted((source / "op_infer").rglob("*.py")):
        relative = path.relative_to(source / "op_infer")
        if any(part.startswith("_") for part in relative.parts[:-1]):
            continue
        if path.stem.startswith("_") and path.stem != "__init__":
            continue
        parts = path.relative_to(source).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        module = model
        for part in parts[1:]:
            module = module.members[part]
        names = [str(name) for name in module.exports or ()]
        if module.exports is None:
            names = [
                name
                for name, member in module.members.items()
                if not name.startswith("_")
                and not member.is_alias
                and not member.is_module
            ]
        for name in sorted(names):
            obj = module.members[name]
            if isinstance(obj, griffe.Alias):
                obj = obj.final_target
            fields, methods = _layout(obj)
            result.append(
                {
                    "import": ".".join(parts) + "." + name,
                    "definition": obj.path,
                    "fields": sorted(fields),
                    "owned_methods": sorted(methods),
                }
            )
    return result


def _layout(obj: griffe.Object) -> tuple[list[str], list[str]]:
    """Resolve fields and methods owned within this library, including bases."""
    fields: list[str] = []
    methods: list[str] = []
    if not obj.is_class:
        return fields, methods
    for name, value in obj.all_members.items():
        member = value.final_target if isinstance(value, griffe.Alias) else value
        if (
            not member.path.startswith("op_infer.")
            or name == "model_config"
            or (name.startswith("_") and name != "__call__")
        ):
            continue
        if member.is_function or "property" in member.labels:
            methods.append(name)
        elif member.is_attribute:
            fields.append(name)
    return fields, methods
