"""Version-isolated posterior/state commits for native continuation (#8/#140).

The existing schema1 posterior store is unchanged. Schema2 couples each numeric
posterior shard with its exact native checkpoint in one authoritative immutable
commit. A mutable head is only a recoverable cache. Linux ext4 and exclusive
cooperative ownership are required; this is not a network or power-loss claim.
"""

from __future__ import annotations

import fcntl
import json
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from op_infer.adapters import _numpyro_state as codec
from op_infer.adapters import posterior_store as storage
from op_infer.adapters.arviz import load_netcdf, write_netcdf
from op_infer.posterior import ArtifactReference, Posterior

if TYPE_CHECKING:
    from collections.abc import Generator
    from types import TracebackType

    from numpy.typing import NDArray

# Schema1 internals are reused only for filesystem and posterior verification.
# Native state and validated tree metadata have heterogeneous backend types.
# ruff: noqa: ANN401, SLF001

__all__ = ["CheckpointLimits", "ResumableStorePlan", "iter_resumable_shards"]


class CheckpointLimits(codec._Limits):
    """Independently fixed checkpoint resource bounds for the new store format.

    Attributes:
        compressed_bytes: Maximum complete compressed NPZ file size.
        numeric_bytes: Maximum aggregate uncompressed numeric leaf bytes.
        metadata_bytes: Maximum canonical checkpoint-envelope size.
        leaves: Maximum numeric leaves and NPZ members.
        nodes: Maximum total metadata tree nodes.
        depth: Maximum nested tree depth.
        rank: Maximum physical or logical array rank.
        dimension: Maximum size of any array dimension.
        npy_header_bytes: Maximum individual NPY header length before allocation.
    """


class ResumableStorePlan(storage._Record):
    """Separate schema2 contract; existing schema1 plans are never upgraded.

    Attributes:
        schema_version: Explicit version for this new record shape.
        posterior: Unchanged posterior layout, target, settings and input contract.
        codec: Exact qualified native-state codec/source identity.
        warmup: Original native warmup count, preserved when reconstructing MCMC.
        limits: Independently chosen checkpoint allocation and file bounds.
    """

    schema_version: Literal[2] = 2
    posterior: storage.PosteriorStorePlan
    codec: ArtifactReference
    warmup: storage._Nonnegative
    limits: CheckpointLimits = Field(default_factory=CheckpointLimits)

    @model_validator(mode="after")
    def _contract(self) -> Self:
        if (
            self.posterior.draws.start != 0
            or self.posterior.sample_axis != "chain"
            or any(type(label) is not int for label in self.posterior.members.labels)
            or self.codec.kind != "numpyro-state-codec-v1"
            or self.posterior.collection.implementation.kind
            != "numpyro-resumable-host-collection-v1"
            or self.limits.metadata_bytes > storage._MAX_RECORD_BYTES
        ):
            msg = "Require the explicit schema2 native-host continuation contract"
            raise ValueError(msg)
        return self

    @property
    def reference(self) -> ArtifactReference:
        """Identify the entire versioned posterior/codec/budget contract."""
        return storage._reference(self, "op-infer-resumable-store-plan-v2")


class _Counter(storage._Record):
    name: str
    per_chain: tuple[storage._Nonnegative, ...]


class _Counters(storage._Record):
    divergences: tuple[storage._Nonnegative, ...]
    values: tuple[_Counter, ...]
    statistics: tuple[_Counter, ...]


def _zero(plan: ResumableStorePlan) -> _Counters:
    counts = (0,) * len(plan.posterior.members.labels)
    return _Counters(
        divergences=counts,
        values=tuple(
            _Counter(name=v.name, per_chain=counts)
            for v in plan.posterior.variables
            if v.group == "posterior"
        ),
        statistics=tuple(
            _Counter(name=v.name, per_chain=counts)
            for v in plan.posterior.variables
            if v.group == "sample_stats"
        ),
    )


def _count(previous: _Counters, posterior: Posterior[Any]) -> _Counters:
    def group(old: tuple[_Counter, ...], variables: Any) -> tuple[_Counter, ...]:
        return tuple(
            _Counter(
                name=item.name,
                per_chain=tuple(
                    before
                    + int(
                        np.count_nonzero(~np.isfinite(np.asarray(item.values)[chain]))
                    )
                    for chain, before in enumerate(record.per_chain)
                ),
            )
            for record, item in zip(old, variables, strict=True)
        )

    diverging = next(v.values for v in posterior.sample_stats if v.name == "diverging")
    return _Counters(
        divergences=tuple(
            before + int(np.count_nonzero(np.asarray(diverging)[chain]))
            for chain, before in enumerate(previous.divergences)
        ),
        values=group(previous.values, posterior.draws),
        statistics=group(previous.statistics, posterior.sample_stats),
    )


class _Opened(storage._Record):
    schema_version: Literal[2] = 2
    attempt: str
    plan: ArtifactReference
    event: Literal["opened"] = "opened"


class _Checkpoint(storage._Record):
    schema_version: Literal[2] = 2
    plan: ArtifactReference
    codec: ArtifactReference
    implementation: ArtifactReference
    attempt: storage.LocalArtifact
    baseline: ArtifactReference | None
    generation: storage._Nonnegative
    stop: storage._Nonnegative
    warmup: storage._Nonnegative
    chains: tuple[int | float | str, ...]
    state_i: tuple[storage._Nonnegative, ...]
    numeric: storage.LocalArtifact
    tree: dict[str, Any]
    layout: ArtifactReference
    adaptation: ArtifactReference
    counters: _Counters


class _Baseline(storage._Record):
    schema_version: Literal[2] = 2
    plan: ArtifactReference
    attempt: storage.LocalArtifact
    checkpoint: storage.LocalArtifact


class _Commit(storage._Record):
    schema_version: Literal[2] = 2
    plan: ArtifactReference
    baseline: ArtifactReference
    generation: storage._Positive
    predecessor: ArtifactReference | None
    draws: storage.DrawRange
    payload: storage.LocalArtifact
    checkpoint: storage.LocalArtifact
    attempt: storage.LocalArtifact


class _Head(storage._Record):
    schema_version: Literal[2] = 2
    plan: ArtifactReference
    baseline: ArtifactReference
    generation: storage._Nonnegative
    stop: storage._Nonnegative
    terminal: ArtifactReference


class _Completion(storage._Record):
    schema_version: Literal[2] = 2
    plan: ArtifactReference
    baseline: ArtifactReference
    terminal: ArtifactReference
    generations: storage._Positive
    draws: storage.DrawRange
    counters: _Counters


def _json_reference(value: object, kind: str) -> ArtifactReference:
    return ArtifactReference.from_bytes(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
        kind=kind,
    )


def _layout(tree: object) -> ArtifactReference:
    return _json_reference(tree, "numpyro-state-layout-v1")


def _adaptation(
    tree: dict[str, Any], arrays: dict[str, NDArray[Any]]
) -> ArtifactReference:
    node = tree["items"][11]
    if node.get("kind") != "adapt":
        msg = "Native HMCState needs the exact HMCAdaptState field"
        raise ValueError(msg)
    names: list[str] = []

    def walk(value: dict[str, Any], recur: Any) -> None:
        if value["kind"] == "leaf":
            names.append(value["name"])
        elif value["kind"] in {"dict", "ordered_dict"}:
            for _key, item in value["items"]:
                recur(item, recur)
        else:
            for item in value.get("items", []):
                recur(item, recur)

    walk(node, walk)
    return _json_reference(
        {
            "tree": node,
            "values": [
                ArtifactReference.from_bytes(
                    arrays[name].tobytes(), kind="native-adaptation-leaf-v1"
                ).model_dump(mode="json")
                for name in names
            ],
        },
        "numpyro-frozen-adaptation-v1",
    )


def _iterations(
    tree: dict[str, Any],
    arrays: dict[str, NDArray[Any]],
    plan: ResumableStorePlan,
    stop: int,
) -> tuple[int, ...]:
    first = tree["items"][0]
    if first.get("kind") != "leaf":
        msg = "Native iteration counter must be an explicit numeric leaf"
        raise ValueError(msg)
    array = arrays[first["name"]]
    chains = len(plan.posterior.members.labels)
    for node in (tree["items"][12], tree["items"][11]["items"][7]):
        if (
            node.get("kind") != "leaf"
            or node.get("rng") != "threefry2x32"
            or node.get("shape") != ([] if chains == 1 else [chains])
        ):
            msg = "Saved native keys must be typed threefry with exact chain layout"
            raise ValueError(msg)
    if (
        array.dtype.kind != "i"
        or array.shape != (() if chains == 1 else (chains,))
        or not np.all(array == plan.warmup + stop)
    ):
        msg = "Native state iteration differs from original warmup plus committed draws"
        raise ValueError(msg)
    return tuple(int(value) for value in array.reshape(-1))


class _ResumableStore:
    def __init__(self, root: str | Path, plan: ResumableStorePlan) -> None:
        self.root = Path(root).absolute()
        self.plan = ResumableStorePlan.model_validate(plan)
        self._handle: int | None = None
        self._attempt: storage.LocalArtifact | None = None
        self._failed = False
        self.generation = 0
        self.terminal: ArtifactReference | None = None
        self.baseline: ArtifactReference | None = None
        self.checkpoint: storage.LocalArtifact | None = None
        self._baseline_envelope: _Checkpoint | None = None
        self.counters = _zero(plan)
        self.completed = False

    @property
    def committed_draws(self) -> int:
        return min(
            self.generation * self.plan.posterior.collection.chunk_size,
            self.plan.posterior.draws.count,
        )

    def __enter__(self) -> Self:
        if self._handle is not None:
            msg = "Resumable store already has an owner"
            raise ValueError(msg)
        storage._safe(self.root.parent, directory=True)
        storage._filesystem(self.root.parent)
        self.root.mkdir(mode=0o700, exist_ok=True)
        storage._safe(self.root, directory=True)
        storage._filesystem(self.root)
        storage._flush(self.root.parent)
        handle = os.open(
            self.root / "OWNER.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        try:
            storage._safe(self.root / "OWNER.lock")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._handle = handle
            self._attempt, self._failed = None, False
            for name in ("commits", "payloads", "attempts", "checkpoints", "envelopes"):
                directory = self.root / name
                directory.mkdir(mode=0o700, exist_ok=True)
                storage._safe(directory, directory=True)
                storage._filesystem(directory)
            storage._flush(self.root)
            path = self.root / "plan.json"
            if path.exists() or path.is_symlink():
                if (
                    storage._read(path, ResumableStorePlan).reference
                    != self.plan.reference
                ):
                    msg = (
                        "Existing resumable plan differs from independent expectations"
                    )
                    raise ValueError(msg)  # noqa: TRY301 -- release owner on all plan failures
            else:
                storage._publish(path, storage._bytes(self.plan))
            opened = _Opened(attempt=uuid.uuid4().hex, plan=self.plan.reference)
            self._attempt = self._publish_record(
                f"attempts/{opened.attempt}-opened.json",
                opened,
                "op-infer-resumable-attempt-v2",
            )
            for artifact in self.plan.posterior.required_artifacts:
                storage.resolve_artifact(
                    artifact, expected=artifact.reference, root=self.root
                )
            self._recover()
        except BaseException as error:
            try:
                if self._attempt is not None and not self._failed:
                    self._fail(error)
            finally:
                self._handle = None
                os.close(handle)
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if exc is not None and self._attempt is not None and not self._failed:
                self._fail(exc)
        finally:
            if self._handle is not None:
                os.close(self._handle)
                self._handle = None

    def _owner(self) -> storage.LocalArtifact:
        if self._handle is None or self._attempt is None or self._failed:
            msg = "Require an active, unfailed exclusive resumable-store attempt"
            raise ValueError(msg)
        return self._attempt

    def _fail(self, error: BaseException) -> None:
        self._failed = True
        try:
            storage._publish(
                self.root / "attempts" / f"{uuid.uuid4().hex}-failed.json",
                (
                    json.dumps(
                        {
                            "schema_version": 2,
                            "attempt": self._attempt.model_dump(mode="json")
                            if self._attempt
                            else None,
                            "event": "failed",
                            "error_type": type(error).__name__,
                            "reason": str(error),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                ).encode(),
            )
        except BaseException as secondary:
            error.add_note(f"Failure-event publication also failed: {secondary}")
            raise error from secondary

    def _event(self, phase: str) -> None:
        """Expose synchronized storage boundaries to finite crash qualification."""

    def _publish_record(
        self, relative: str, record: storage._Record, kind: str
    ) -> storage.LocalArtifact:
        payload = storage._bytes(record)
        storage._publish(self.root / relative, payload)
        return storage.LocalArtifact(
            reference=ArtifactReference.from_bytes(payload, kind=kind),
            relative_path=relative,
            bytes=len(payload),
        )

    def _attempt_record(self, artifact: storage.LocalArtifact) -> None:
        if (
            artifact.reference.kind != "op-infer-resumable-attempt-v2"
            or not artifact.relative_path.startswith("attempts/")
            or artifact.bytes > storage._MAX_RECORD_BYTES
        ):
            msg = "Checkpoint attempt has an invalid kind, path or byte budget"
            raise ValueError(msg)
        path = storage.resolve_artifact(
            artifact, expected=artifact.reference, root=self.root
        )
        opened = storage._read(path, _Opened)
        if (
            opened.plan != self.plan.reference
            or artifact.relative_path != f"attempts/{opened.attempt}-opened.json"
        ):
            msg = "Checkpoint attempt does not belong to the exact plan"
            raise ValueError(msg)

    def _read_checkpoint(
        self,
        artifact: storage.LocalArtifact,
        generation: int,
        stop: int,
        baseline: ArtifactReference | None,
    ) -> tuple[_Checkpoint, dict[str, NDArray[Any]]]:
        if (
            artifact.reference.kind != "op-infer-native-checkpoint-envelope-v2"
            or not artifact.relative_path.startswith("envelopes/")
            or artifact.bytes > self.plan.limits.metadata_bytes
        ):
            msg = "Checkpoint envelope differs from its kind, path or bound"
            raise ValueError(msg)
        path = storage.resolve_artifact(
            artifact, expected=artifact.reference, root=self.root
        )
        envelope = storage._read(path, _Checkpoint)
        if (
            envelope.plan != self.plan.reference
            or envelope.codec != self.plan.codec
            or envelope.implementation != self.plan.posterior.collection.implementation
            or envelope.baseline != baseline
            or envelope.generation != generation
            or envelope.stop != stop
            or envelope.warmup != self.plan.warmup
            or envelope.chains != self.plan.posterior.members.labels
            or envelope.numeric.reference.kind != "numpyro-native-state-npz-v1"
            or not envelope.numeric.relative_path.startswith("checkpoints/")
            or envelope.numeric.bytes > self.plan.limits.compressed_bytes
        ):
            msg = "Checkpoint identity, runtime, layout or coverage conflicts"
            raise ValueError(msg)
        self._attempt_record(envelope.attempt)
        numeric = storage.resolve_artifact(
            envelope.numeric, expected=envelope.numeric.reference, root=self.root
        )
        arrays = codec._load_arrays(numeric, envelope.tree, self.plan.limits)
        if (
            envelope.layout != _layout(envelope.tree)
            or envelope.adaptation != _adaptation(envelope.tree, arrays)
            or envelope.state_i != _iterations(envelope.tree, arrays, self.plan, stop)
        ):
            msg = "Checkpoint native layout, adaptation or iteration conflicts"
            raise ValueError(msg)
        if self._baseline_envelope is not None and (
            envelope.layout != self._baseline_envelope.layout
            or envelope.adaptation != self._baseline_envelope.adaptation
        ):
            msg = "Native layout or adaptation changed after the committed baseline"
            raise ValueError(msg)
        return envelope, arrays

    def _write_checkpoint(
        self, state: Any, generation: int, stop: int, counters: _Counters
    ) -> storage.LocalArtifact:
        tree, arrays = codec._encode(state, self.plan.limits)
        relative = f"checkpoints/{uuid.uuid4().hex}.npz"
        path = self.root / relative
        with path.open("xb") as stream:
            # Leaf names are fixed, never the library's reserved allow_pickle key.
            writer: Any = np.savez_compressed
            writer(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        storage._flush(path.parent)
        numeric = storage.LocalArtifact(
            reference=ArtifactReference(
                kind="numpyro-native-state-npz-v1", digest=storage._digest(path)
            ),
            relative_path=relative,
            bytes=path.stat().st_size,
        )
        envelope = _Checkpoint(
            plan=self.plan.reference,
            codec=self.plan.codec,
            implementation=self.plan.posterior.collection.implementation,
            attempt=self._owner(),
            baseline=self.baseline,
            generation=generation,
            stop=stop,
            warmup=self.plan.warmup,
            chains=self.plan.posterior.members.labels,
            state_i=_iterations(tree, arrays, self.plan, stop),
            numeric=numeric,
            tree=tree,
            layout=_layout(tree),
            adaptation=_adaptation(tree, arrays),
            counters=counters,
        )
        if (
            len(storage._bytes(envelope)) > self.plan.limits.metadata_bytes
            or numeric.bytes > self.plan.limits.compressed_bytes
        ):
            msg = "Native checkpoint exceeds its independently fixed file budgets"
            raise ValueError(msg)
        artifact = self._publish_record(
            f"envelopes/{uuid.uuid4().hex}.json",
            envelope,
            "op-infer-native-checkpoint-envelope-v2",
        )
        verified, restored = self._read_checkpoint(
            artifact, generation, stop, self.baseline
        )
        if verified != envelope or any(
            restored[name].dtype != array.dtype
            or restored[name].shape != array.shape
            or restored[name].tobytes() != array.tobytes()
            for name, array in arrays.items()
        ):
            msg = "Checkpoint readback changed exact numeric values"
            raise ValueError(msg)
        del arrays, restored
        return artifact

    def publish_baseline(self, state: Any) -> None:
        self._owner()
        if self.baseline is not None or self.generation:
            msg = "A committed native baseline is immutable"
            raise ValueError(msg)
        try:
            checkpoint = self._write_checkpoint(state, 0, 0, _zero(self.plan))
            self._event("baseline_state_verified")
            record = _Baseline(
                plan=self.plan.reference, attempt=self._owner(), checkpoint=checkpoint
            )
            artifact = self._publish_record(
                "baseline.json", record, "op-infer-native-baseline-v2"
            )
            self.baseline, self.checkpoint = artifact.reference, checkpoint
            self._baseline_envelope, arrays = self._read_checkpoint(
                checkpoint, 0, 0, None
            )
            del arrays
            self._event("baseline_committed")
            self._write_head()
        except BaseException as error:
            self._fail(error)
            raise

    def _write_head(self) -> None:
        if self.baseline is None:
            return
        head = _Head(
            plan=self.plan.reference,
            baseline=self.baseline,
            generation=self.generation,
            stop=self.committed_draws,
            terminal=self.terminal or self.baseline,
        )
        storage._publish(self.root / "head.json", storage._bytes(head), replace=True)

    def _verify_generation(
        self,
        generation: int,
        predecessor: ArtifactReference | None,
        counters: _Counters,
    ) -> tuple[_Commit, ArtifactReference, _Counters, Posterior[Any]]:
        commit = storage._read(storage._commit_path(self.root, generation), _Commit)
        draws = storage._range(self.plan.posterior, generation)
        if (
            self.baseline is None
            or commit.plan != self.plan.reference
            or commit.baseline != self.baseline
            or commit.generation != generation
            or commit.predecessor != predecessor
            or commit.draws != draws
            or commit.payload.reference.kind != "op-infer-posterior-netcdf-v1"
            or not commit.payload.relative_path.startswith("payloads/")
            or commit.payload.bytes > self.plan.posterior.collection.max_shard_bytes
        ):
            msg = "Generation has conflicting baseline, predecessor, payload or range"
            raise ValueError(msg)
        self._attempt_record(commit.attempt)
        envelope, arrays = self._read_checkpoint(
            commit.checkpoint, generation, draws.stop, self.baseline
        )
        del arrays
        if envelope.attempt != commit.attempt:
            msg = "Generation state and posterior belong to different attempts"
            raise ValueError(msg)
        path = storage.resolve_artifact(
            commit.payload, expected=commit.payload.reference, root=self.root
        )
        storage._preflight_snapshot(path, self.plan.posterior, draws)
        posterior = load_netcdf(path, expected=self.plan.posterior.provenance)
        storage._check_posterior(posterior, self.plan.posterior, draws)
        actual = _count(counters, posterior)
        if envelope.counters != actual:
            msg = "Checkpoint counters differ from bounded streaming shard counts"
            raise ValueError(msg)
        return (
            commit,
            storage._reference(commit, "op-infer-resumable-generation-v2"),
            actual,
            posterior,
        )

    def _recover(self) -> None:  # noqa: C901 -- bounded authoritative baseline/generation verification
        self.generation, self.terminal, self.baseline, self.checkpoint = (
            0,
            None,
            None,
            None,
        )
        self._baseline_envelope = None
        self.counters, self.completed = _zero(self.plan), False
        baseline_path, head_path = self.root / "baseline.json", self.root / "head.json"
        head = (
            storage._read(head_path, _Head)
            if head_path.exists() or head_path.is_symlink()
            else None
        )
        if baseline_path.exists() or baseline_path.is_symlink():
            baseline = storage._read(baseline_path, _Baseline)
            if baseline.plan != self.plan.reference:
                msg = "Baseline belongs to another plan"
                raise ValueError(msg)
            self._attempt_record(baseline.attempt)
            envelope, arrays = self._read_checkpoint(baseline.checkpoint, 0, 0, None)
            del arrays
            if envelope.attempt != baseline.attempt or envelope.counters != _zero(
                self.plan
            ):
                msg = "Baseline warmup attempt or zero-draw counters conflict"
                raise ValueError(msg)
            self.baseline = storage._reference(baseline, "op-infer-native-baseline-v2")
            self._baseline_envelope, self.checkpoint = envelope, baseline.checkpoint
        if head is not None and (
            head.plan != self.plan.reference
            or head.baseline != self.baseline
            or head.generation > self.plan.posterior.generations
            or (
                head.generation == 0
                and (head.stop != 0 or head.terminal != self.baseline)
            )
        ):
            msg = "Head conflicts with the verified baseline or plan"
            raise ValueError(msg)
        for generation in range(1, self.plan.posterior.generations + 1):
            path = storage._commit_path(self.root, generation)
            if not path.exists() and not path.is_symlink():
                break
            commit, reference, counters, posterior = self._verify_generation(
                generation, self.terminal, self.counters
            )
            del posterior
            if (
                head is not None
                and head.generation == generation
                and (head.stop != commit.draws.stop or head.terminal != reference)
            ):
                msg = "Head conflicts with its authoritative generation"
                raise ValueError(msg)
            self.generation, self.terminal = generation, reference
            self.checkpoint, self.counters = commit.checkpoint, counters
        storage._check_commit_names(
            self.root, self.plan.posterior, prefix=self.generation
        )
        if head is not None and head.generation > self.generation:
            msg = "Head is ahead of missing or corrupt generations"
            raise ValueError(msg)
        if self.baseline is not None:
            expected = _Head(
                plan=self.plan.reference,
                baseline=self.baseline,
                generation=self.generation,
                stop=self.committed_draws,
                terminal=self.terminal or self.baseline,
            )
            if head != expected:
                self._write_head()
                self._event("head_repaired")
        completion = self.root / "completion.json"
        if completion.exists() or completion.is_symlink():
            self._check_completion(storage._read(completion, _Completion))
            self.completed = True

    def restore_state(self) -> Any:
        self._owner()
        if self.checkpoint is None or self.baseline is None:
            msg = "No verified committed native checkpoint is available"
            raise ValueError(msg)
        envelope, arrays = self._read_checkpoint(
            self.checkpoint,
            self.generation,
            self.committed_draws,
            None if self.generation == 0 else self.baseline,
        )
        state = codec._restore(envelope.tree, arrays, self.plan.limits)
        del arrays
        return state

    def append(self, posterior: Posterior[Any], state: Any) -> None:
        self._owner()
        try:
            self._append(posterior, state)
        except BaseException as error:
            self._fail(error)
            raise

    def _append(self, posterior: Posterior[Any], state: Any) -> None:
        if self.baseline is None or self.generation >= self.plan.posterior.generations:
            msg = "Require a baseline and an uncommitted planned generation"
            raise ValueError(msg)
        generation = self.generation + 1
        draws = storage._range(self.plan.posterior, generation)
        storage._check_posterior(posterior, self.plan.posterior, draws)
        relative = f"payloads/{uuid.uuid4().hex}.nc"
        path = self.root / relative
        write_netcdf(posterior, path)
        storage._flush(path.parent)
        payload = storage.LocalArtifact(
            reference=ArtifactReference(
                kind="op-infer-posterior-netcdf-v1", digest=storage._digest(path)
            ),
            relative_path=relative,
            bytes=path.stat().st_size,
        )
        if payload.bytes > self.plan.posterior.collection.max_shard_bytes:
            msg = "Posterior shard exceeds its independent file budget"
            raise ValueError(msg)
        storage._preflight_snapshot(path, self.plan.posterior, draws)
        restored = load_netcdf(path, expected=self.plan.posterior.provenance)
        storage._check_posterior(restored, self.plan.posterior, draws)
        del restored
        self._event("posterior_flushed")
        counters = _count(self.counters, posterior)
        checkpoint = self._write_checkpoint(state, generation, draws.stop, counters)
        self._event("state_verified")
        commit = _Commit(
            plan=self.plan.reference,
            baseline=self.baseline,
            generation=generation,
            predecessor=self.terminal,
            draws=draws,
            payload=payload,
            checkpoint=checkpoint,
            attempt=self._owner(),
        )
        storage._publish(
            storage._commit_path(self.root, generation), storage._bytes(commit)
        )
        self.generation = generation
        self.terminal = storage._reference(commit, "op-infer-resumable-generation-v2")
        self.checkpoint, self.counters = checkpoint, counters
        self._event("generation_committed")
        self._write_head()

    def _expected_completion(self) -> _Completion:
        if (
            self.baseline is None
            or self.terminal is None
            or self.generation != self.plan.posterior.generations
        ):
            msg = "Completion requires all planned native-state/posterior generations"
            raise ValueError(msg)
        return _Completion(
            plan=self.plan.reference,
            baseline=self.baseline,
            terminal=self.terminal,
            generations=self.generation,
            draws=self.plan.posterior.draws,
            counters=self.counters,
        )

    def _check_completion(self, value: _Completion) -> None:
        if value != self._expected_completion():
            msg = "Completion conflicts with authoritative coverage or counters"
            raise ValueError(msg)

    def complete(self) -> storage.StoreReference:
        self._owner()
        self._recover()
        completion = self._expected_completion()
        path = self.root / "completion.json"
        if not path.exists():
            storage._publish(path, storage._bytes(completion))
        else:
            self._check_completion(storage._read(path, _Completion))
        self.completed = True
        self._event("completion_committed")
        return storage.StoreReference(
            plan=self.plan.reference,
            completion=storage._reference(
                completion, "op-infer-resumable-completion-v2"
            ),
        )


def iter_resumable_shards(
    reference: storage.StoreReference, *, expected: ResumableStorePlan, root: str | Path
) -> Generator[Posterior[NDArray[np.generic]], None, None]:
    """Verify a completed schema2 store and yield one numeric shard at a time.

    Exhaustion verifies every state/shard commit and all cumulative counters.
    The exclusive owner prevents concurrent mutation during bounded inspection.
    No native state is reconstructed and no model is executed by this reader.
    """
    expected = ResumableStorePlan.model_validate(expected)
    if reference.plan != expected.reference:
        msg = "Resumable store reference differs from independent plan"
        raise ValueError(msg)
    with _ResumableStore(root, expected) as store:
        if not store.completed or store.complete() != reference:
            msg = "Resumable store completion differs from the retained reference"
            raise ValueError(msg)
        predecessor = None
        counters = _zero(expected)
        for generation in range(1, expected.posterior.generations + 1):
            _commit, predecessor, counters, posterior = store._verify_generation(
                generation, predecessor, counters
            )
            yield posterior
            del posterior
