"""Reject missing fields and stale externally rendered record contracts."""

from __future__ import annotations

import json
from pathlib import Path

import griffe

from scripts.api_record_notes import check_notes
from scripts.api_surface import discover

ROOT = Path(__file__).resolve().parents[1]


def test_external_record_layouts() -> None:
    """Supplemental contracts describe exactly the canonical source fields."""
    assert check_notes(ROOT) == []


def test_external_record_render_and_layout_failures(tmp_path: Path) -> None:
    """Actual table cells, rather than unrelated occurrences, must match prose."""
    from unittest.mock import patch  # noqa: PLC0415

    (tmp_path / "scripts").mkdir()
    definition = "op_infer.example.Record"
    fields = {"value": "Retained value."}
    contract = {
        "records": {
            definition: {
                "fields": fields,
                "reference": "record/index.html#record",
            }
        }
    }
    manifest = tmp_path / "scripts/api_record_contracts.json"
    manifest.write_text(json.dumps(contract))
    page = tmp_path / "site/record/index.html"
    page.parent.mkdir(parents=True)
    page.write_text(
        '<h2 id="record">Record</h2>'
        "<table><tr><td><code>value</code></td><td>Retained value.</td></tr></table>"
    )
    with patch(
        "scripts.api_record_notes.discover",
        return_value=[{"definition": definition, "fields": ["value"]}],
    ):
        assert check_notes(tmp_path, tmp_path / "site") == []
        page.write_text(page.read_text().replace("Retained value.", "Stale value."))
        assert check_notes(tmp_path, tmp_path / "site") == [
            f"Stale record contract: {definition}.value"
        ]
        fields["missing"] = "Missing field."
        manifest.write_text(json.dumps(contract))
        assert f"Record contract layout differs: {definition}" in check_notes(tmp_path)
        page.unlink()
        assert "Missing record contract page: record/index.html" in check_notes(
            tmp_path, tmp_path / "site"
        )


def test_every_core_record_has_field_contracts() -> None:
    """Every canonical field is explained in source Attributes or a checked table."""
    contracts = json.loads((ROOT / "scripts/api_record_contracts.json").read_text())[
        "records"
    ]
    model = griffe.load("op_infer", search_paths=[str(ROOT / "src")])
    seen: set[str] = set()
    for row in discover(ROOT):
        definition = str(row["definition"])
        if not row["fields"] or definition in seen:
            continue
        seen.add(definition)
        if definition in contracts:
            continue
        module, name = definition.rsplit(".", 1)
        obj = model.get_member(module.removeprefix("op_infer.")).members[name]
        assert obj.docstring is not None, definition
        fields = {
            item.name
            for section in obj.docstring.parse("google")
            if section.kind.value == "attributes"
            for item in section.value
        }
        source_fields = row["fields"]
        assert isinstance(source_fields, list)
        assert fields == set(source_fields), definition


def test_provider_missing_definition_and_private_member_fail(tmp_path: Path) -> None:
    """Provider class anchors and private hooks are checked beyond field tables."""
    from unittest.mock import patch  # noqa: PLC0415

    definition = "flepimop2.process.op_infer.InferProcess"
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/api_record_contracts.json").write_text(
        json.dumps(
            {
                "records": {
                    definition: {
                        "fields": {},
                        "reference": "provider/index.html#fields",
                    }
                }
            }
        )
    )
    page = tmp_path / "site/provider/index.html"
    page.parent.mkdir(parents=True)
    page.write_text('<h2 id="fields">Fields</h2>')
    with (
        patch("scripts.api_record_notes.discover", return_value=[]),
        patch(
            "scripts.api_record_notes._provider_layouts", return_value={definition: []}
        ),
    ):
        assert f"Missing provider reference: {definition}" in check_notes(
            tmp_path, tmp_path / "site"
        )
        page.write_text(
            f'<h2 id="fields">Fields</h2><h2 id="{definition}">Class</h2>'
            f'<h3 id="{definition}._process">Private</h3>'
        )
        assert f"Private provider reference: {definition}._process" in check_notes(
            tmp_path, tmp_path / "site"
        )
