"""Publish manufactured posterior shards for #8 without running a sampler."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from op_infer.adapters.posterior_store import (
    CollectionPolicy,
    DrawRange,
    PosteriorStore,
    PosteriorStorePlan,
    VariableLayout,
    iter_posterior_shards,
)
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    Coordinate,
    LikelihoodTargetReference,
    Posterior,
    Provenance,
    Qualification,
    SampledVariable,
)


def _reference(
    value: str, kind: str = "posterior-shard-example-definition-v1"
) -> ArtifactReference:
    return ArtifactReference.from_bytes(value.encode(), kind=kind)


def run_example(directory: Path) -> dict[str, int]:
    """Retain five identifiable fixture values per chain and verify streamed reading.

    Args:
        directory: New output directory; existing output is never overwritten.

    Returns:
        Exact fixture member, draw and shard counts, with no fit/adequacy claim.
    """
    directory.mkdir(mode=0o700)
    provenance = Provenance(
        schema_version=1,
        prior=_reference("No prior: manufactured array storage control"),
        design=_reference("chains=(17,29); five draws each; no observation data"),
        simulator=_reference("Manufactured values 100*chain_position + draw_index"),
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=_reference("Storage qualification; no posterior density"),
            evaluated=_reference("Storage qualification; no posterior density"),
            qualification=Qualification(
                status="unqualified",
                scope=_reference("No inference target"),
                reason="This engineering fixture does not fit a statistical model",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="storage_qualification",
        estimator_settings=_reference("No sampler or diagnostic adequacy decision"),
        backend_versions=(BackendVersion(name="numpy", version=np.__version__),),
        commit=ArtifactReference.from_bytes(
            Path(__file__).read_bytes(), kind="posterior-shard-example-source-v1"
        ),
    )
    plan = PosteriorStorePlan(
        fit_id="manufactured-two-chain-five-draw-control",
        provenance=provenance,
        model_arguments=_reference("No native model arguments"),
        members=Coordinate(name="chain", labels=(17, 29)),
        variables=(VariableLayout(group="posterior", name="theta", dtype="<f8"),),
        draws=DrawRange(start=0, stop=5),
        collection=CollectionPolicy(
            chunk_size=2,
            implementation=_reference(
                "Public host-snapshot writer; no native collector"
            ),
        ),
    )
    with PosteriorStore(directory / "store", plan) as store:
        for start, stop in ((0, 2), (2, 4), (4, 5)):
            values = np.arange(start, stop, dtype=np.float64)[None, :] + np.array(
                [[0.0], [100.0]]
            )
            store.append(
                Posterior(
                    draws=(SampledVariable("theta", values),),
                    coordinates=(
                        plan.members,
                        Coordinate(name="draw", labels=tuple(range(start, stop))),
                    ),
                    provenance=provenance,
                )
            )
        reference = store.complete()
    # Keep the expected plan and completion identity outside the store being read.
    with (directory / "expected-plan.json").open("x") as stream:
        stream.write(plan.model_dump_json(indent=2) + "\n")
    with (directory / "store-reference.json").open("x") as stream:
        stream.write(reference.model_dump_json(indent=2) + "\n")
    count = 0
    shards = 0
    for shard in iter_posterior_shards(
        reference, expected=plan, root=directory / "store"
    ):
        labels = shard.coordinates[1].labels
        wanted = np.array(labels, dtype=np.float64)[None, :] + np.array(
            [[0.0], [100.0]]
        )
        np.testing.assert_array_equal(shard.draws[0].values, wanted)
        count += len(labels)
        shards += 1
    return {"members": 2, "draws_per_member": count, "shards": shards}


if __name__ == "__main__":
    print(json.dumps(run_example(Path(sys.argv[1])), sort_keys=True))  # noqa: T201 -- explicit standalone receipt
