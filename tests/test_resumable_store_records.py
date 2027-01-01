"""Golden schema1 compatibility and explicit schema2 records without native fits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from op_infer.adapters import posterior_store as old
from op_infer.adapters import resumable_store as new
from op_infer.posterior import ArtifactReference

# Golden records intentionally include private immutable storage-record shapes.
# ruff: noqa: SLF001

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/posterior-store-v1-golden.json").read_text()
)["records"]
CLASSES: dict[str, type[BaseModel]] = {
    "CollectionPolicy": old.CollectionPolicy,
    "PosteriorStorePlan": old.PosteriorStorePlan,
    "_Commit": old._Commit,
    "_Head": old._Head,
    "_Completion": old._Completion,
}


@pytest.mark.parametrize("index", range(5))
def test_original_canonical_bytes_and_references(index: int) -> None:
    """Version1 defaults, shapes and digests match fixed historical bytes."""
    row = GOLDEN[index]
    payload = row["canonical"].encode()
    record = CLASSES[row["class"]].model_validate_json(payload)
    assert hashlib.sha256(payload).hexdigest() == row["sha256"]
    assert old._bytes(record) == payload
    if row["reference_kind"] is not None:
        assert (
            old._reference(record, row["reference_kind"]).digest
            == f"sha256:{row['sha256']}"
        )


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("value", [None, "continuation-codec"])
def test_schema1_refuses_continuation_field_presence(
    index: int, value: str | None
) -> None:
    """Explicit null is still an extra field; schema1 bytes cannot gain state."""
    row = GOLDEN[index]
    data = json.loads(row["canonical"])
    data["codec"] = value
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CLASSES[row["class"]].model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    "problem", ["version", "codec", "implementation", "missing", "float_chains"]
)
def test_schema2_requires_its_complete_separate_contract(problem: str) -> None:
    """New plans require correct versions/reference kinds and integer chains."""
    posterior = json.loads(GOLDEN[0]["canonical"])
    posterior["collection"]["implementation"] = ArtifactReference.from_bytes(
        b"manufactured resumable collector", kind="numpyro-resumable-host-collection-v1"
    ).model_dump(mode="json")
    data = {
        "schema_version": 2,
        "posterior": posterior,
        "codec": ArtifactReference.from_bytes(
            b"manufactured codec", kind="numpyro-state-codec-v1"
        ).model_dump(mode="json"),
        "warmup": 32,
    }
    original = new.ResumableStorePlan.model_validate_json(json.dumps(data))
    assert original.schema_version == 2
    assert original.posterior.schema_version == 1
    if problem == "version":
        data["schema_version"] = 1
    elif problem == "codec":
        data["codec"]["kind"] = "op-infer-posterior-store-plan-v1"
    elif problem == "implementation":
        posterior["collection"]["implementation"]["kind"] = (
            "numpyro-bounded-collection-v1"
        )
    elif problem == "missing":
        del data["codec"]
    else:
        posterior["members"]["labels"] = [0.0]
    with pytest.raises(ValidationError):
        new.ResumableStorePlan.model_validate_json(json.dumps(data))
