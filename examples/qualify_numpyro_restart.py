"""One externally budgeted row of the fixed 36-process restart qualification.

The caller owns scheduling, source/environment checks, one-time grants, barrier
acknowledgement, SIGKILL and predecessor receipts. This command never spawns a
worker, sends a signal or retries. Run no native row without prospective review.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import resource
import sys
import time
import traceback
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from op_infer.adapters import _numpyro_state as codec
from op_infer.adapters import numpyro as fitting
from op_infer.adapters import numpyro_resumable as adapter
from op_infer.adapters import numpyro_store as bounded
from op_infer.adapters import posterior_store as old_storage
from op_infer.adapters import resumable_store as storage
from op_infer.adapters.arviz import load_netcdf, write_netcdf
from op_infer.posterior import ArtifactReference, Posterior, SampledVariable

# Exact native instrumentation and allowlisted trees have backend-defined types.
# ruff: noqa: ANN401, SLF001, T201

controls = importlib.import_module("examples.qualify_numpyro_store")
PLAN_PATH = Path(__file__).with_name("numpyro_restart_plan.json")
PLAN = json.loads(PLAN_PATH.read_text())


def _json(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    old_storage._flush(path.parent)


def _numeric(path: Path, values: dict[str, Any]) -> None:
    writer: Any = np.savez_compressed
    with path.open("xb") as stream:
        writer(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    old_storage._flush(path.parent)


def _row(identity: str) -> dict[str, Any]:
    return next(row for row in PLAN["rows"] if row["id"] == identity)


def _setup_call(  # noqa: PLR0913, PLR0917 -- explicit bounded observation identity
    output: Path,
    identity: str,
    name: str,
    index: int,
    context: dict[str, Any],
    function: Any,
    *values: Any,
    **options: Any,
) -> Any:
    """Persist Python initialization/tracing boundaries, including failures."""
    event = {
        "name": name,
        "index": index,
        "row": identity,
        "context": dict(context),
        "scope": "Python call/trace observation, not a physical native transition",
    }
    path = output / f"setup-{name}-{index:03d}"
    _json(path.with_name(path.name + "-started.json"), event)
    print(f"RESTART_SETUP_START {identity} {name} {index}", file=sys.stderr, flush=True)
    started = time.perf_counter()
    try:
        result = function(*values, **options)
    except BaseException as error:
        event.update(
            error=type(error).__name__,
            reason=str(error),
            traceback=traceback.format_exc(),
            observed_call_seconds=time.perf_counter() - started,
        )
        _json(path.with_name(path.name + "-failed.json"), event)
        print(
            f"RESTART_SETUP_FAILED {identity} {name} {index}",
            file=sys.stderr,
            flush=True,
        )
        raise
    event["observed_call_seconds"] = time.perf_counter() - started
    _json(path.with_name(path.name + "-completed.json"), event)
    print(f"RESTART_SETUP_END {identity} {name} {index}", file=sys.stderr, flush=True)
    return result


def _resources() -> dict[str, object]:
    group = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    root = Path("/sys/fs/cgroup") / group.lstrip("/")
    expected = {
        "memory.max": "6442450944",
        "memory.swap.max": "0",
        "cpu.max": "400000 100000",
    }
    actual = {name: (root / name).read_text().strip() for name in expected}
    affinity = sorted(os.sched_getaffinity(0))
    if actual != expected or len(affinity) != 4:
        msg = "Restart controls require four CPUs, 6GiB and zero swap in a fresh worker"
        raise RuntimeError(msg)
    return {"cgroup": actual, "affinity": affinity}


def _case(row: dict[str, Any]) -> tuple[Any, ...]:
    fixture_file = controls.__file__
    if fixture_file is None:
        msg = "Native control requires the exact readable model fixture source"
        raise ValueError(msg)
    settings, args, kwargs, provenance = controls._case(
        "scalar" if row["target"] == "S" else "correlated",
        row["chains"],
        total=13,
        warmup=32,
        seed=14,
    )
    settings = fitting.NutsSettings.model_validate(
        settings.model_copy(update={"dense_mass": row["dense_mass"]})
    )
    source = ArtifactReference.from_bytes(
        json.dumps(
            {
                "qualification": old_storage._digest(Path(__file__)),
                "normal_fixture": old_storage._digest(Path(fixture_file)),
                "plan": old_storage._digest(PLAN_PATH),
            },
            sort_keys=True,
        ).encode(),
        kind="numpyro-restart-control-source-v1",
    )
    provenance = provenance.model_copy(
        update={
            "estimator_settings": settings.reference,
            "simulator": source,
            "commit": source,
        }
    )
    posterior = controls._plan(
        settings, args, kwargs, provenance, 4, dispatch="native_host"
    )
    posterior = posterior.model_copy(
        update={
            "fit_id": row["store_id"] or row["id"],
            "collection": posterior.collection.model_copy(
                update={"implementation": adapter.numpyro_resumable_reference()}
            ),
        }
    )
    plan = storage.ResumableStorePlan(
        posterior=posterior, codec=adapter.numpyro_state_codec_reference(), warmup=32
    )
    return settings, args, kwargs, provenance, plan


def _save_state(path: Path, state: Any) -> None:
    tree, arrays = codec._encode(state, storage.CheckpointLimits())
    _numeric(path.with_suffix(".npz"), arrays)
    _json(
        path.with_suffix(".json"),
        {"tree": tree, "numeric_sha256": old_storage._digest(path.with_suffix(".npz"))},
    )
    del arrays


def _host(posterior: Any) -> Posterior[Any]:
    return Posterior(
        draws=tuple(
            SampledVariable(v.name, np.array(v.values, copy=True), v.dims)
            for v in posterior.draws
        ),
        sample_stats=tuple(
            SampledVariable(v.name, np.array(v.values, copy=True), v.dims)
            for v in posterior.sample_stats
        ),
        coordinates=posterior.coordinates,
        provenance=posterior.provenance,
    )


def _barrier_matches(row: dict[str, Any], phase: str, store: Any) -> bool:
    if row["role"] != "kill":
        return False
    expected = "head_repaired" if row["synthetic_head_fault"] else row["barrier"]
    return (
        phase == expected
        and store.generation == row["barrier_committed_generation"]
        and store.committed_draws == row["barrier_committed_stop"]
    )


def _run_owned(identity: str, output: Path, store_root: Path) -> dict[str, Any]:  # noqa: C901, PLR0915 -- finite native/publication observation boundaries
    archive_sha = os.environ.get("RESTART_SOURCE_ARCHIVE_SHA256", "")
    worker_sha = os.environ.get("RESTART_WORKER_IDENTITY_SHA256", "")
    if any(
        len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
        for value in (archive_sha, worker_sha)
    ):
        msg = "One-row controls require external frozen source and worker identities"
        raise RuntimeError(msg)
    row = _row(identity)
    _json(output / "planned-row.json", row)
    resources = _resources()
    old_storage._filesystem(output)
    if row["role"] in {"kill", "uninterrupted"} and store_root.exists():
        msg = "Initial controls require a fresh, previously absent store"
        raise ValueError(msg)
    if row["role"] == "resume" and not store_root.is_dir():
        msg = "Resume requires its exact externally verified predecessor store"
        raise ValueError(msg)
    settings, args, kwargs, provenance, plan = _case(row)
    _json(output / "expected-plan.json", plan.model_dump(mode="json"))
    _json(output / "settings.json", settings.model_dump(mode="json"))
    _json(
        output / "execution.json",
        {
            "row": row,
            "resource_preflight": resources,
            "plan_file_sha256": old_storage._digest(PLAN_PATH),
            "plan": plan.reference.model_dump(mode="json"),
            "native_sources": {**bounded._NATIVE_SOURCES, **adapter._SOURCES},
            "versions": bounded._VERSIONS,
            "source": provenance.commit.model_dump(mode="json"),
            "store": str(store_root),
            "pid": os.getpid(),
            "source_archive_sha256": archive_sha,
            "worker_identity_sha256": worker_sha,
            "guarded_by": (
                "required external source/environment/grant/time-limit/"
                "predecessor review"
            ),
        },
    )
    jax, infer = (
        importlib.import_module("jax"),
        importlib.import_module("numpyro.infer"),
    )
    fitting._check_runtime(jax, settings)
    original = infer.MCMC
    original_kernel = infer.NUTS
    encode_state, decode_arrays = codec._encode, codec._load_arrays
    batch_copy = bounded._copy_batch
    checkpoint_write = storage._ResumableStore._write_checkpoint
    head_write = storage._ResumableStore._write_head
    snapshot_write = write_netcdf
    observations: list[dict[str, Any]] = []
    previous_samples: list[Any] = []
    obsolete_host: dict[str, list[Any]] = {
        name: []
        for name in (
            "posterior_host",
            "checkpoint_encode_host",
            "checkpoint_decode_host",
        )
    }
    release_checks = 0
    lifecycle = {
        "kernel_constructions": 0,
        "mcmc_constructions": 0,
        "kernel_initializations": 0,
        "python_model_calls": 0,
    }
    candidate: dict[str, Any] = {}
    charged = {"warmup_per_chain": 0, "retained_per_chain": 0}
    synthetic = {"omitted_head": False}
    context: dict[str, Any] = {"native_call": None, "phase": "outside-native-run"}

    def lifecycle_event(name: str) -> None:
        if row["role"] == "resume" and row["expected_committed_start"] == 13:
            msg = "Completed-prefix resume attempted native construction/init/model"
            raise RuntimeError(msg)
        if lifecycle[name] >= 64:
            msg = "Python lifecycle observations exceeded the fixed safety limit64"
            raise RuntimeError(msg)
        lifecycle[name] += 1

    def model(*values: Any, **options: Any) -> Any:
        lifecycle_event("python_model_calls")
        return _setup_call(
            output,
            identity,
            "python_model_calls",
            lifecycle["python_model_calls"],
            context,
            controls._model,
            *values,
            **options,
        )

    class ObservedKernel(original_kernel):  # type: ignore[valid-type, misc]
        def __init__(self, *values: Any, **options: Any) -> None:
            lifecycle_event("kernel_constructions")
            super().__init__(*values, **options)

        def init(self, *values: Any, **options: Any) -> Any:
            lifecycle_event("kernel_initializations")
            return _setup_call(
                output,
                identity,
                "kernel_initializations",
                lifecycle["kernel_initializations"],
                context,
                super().init,
                *values,
                **options,
            )

    def encode(*values: Any, **options: Any) -> Any:
        tree, arrays = encode_state(*values, **options)
        obsolete_host["checkpoint_encode_host"].extend(
            weakref.ref(value) for value in arrays.values()
        )
        return tree, arrays

    def decode(*values: Any, **options: Any) -> Any:
        arrays = decode_arrays(*values, **options)
        obsolete_host["checkpoint_decode_host"].extend(
            weakref.ref(value) for value in arrays.values()
        )
        return arrays

    def copy_batch(*values: Any, **options: Any) -> Any:
        posterior = batch_copy(*values, **options)
        obsolete_host["posterior_host"].extend(
            weakref.ref(variable.values)
            for variable in (*posterior.draws, *posterior.sample_stats)
        )
        return posterior

    def released(*, final: bool = False) -> None:
        nonlocal release_checks
        native_live = sum(reference() is not None for reference in previous_samples)
        host_live = {
            name: sum(reference() is not None for reference in references)
            for name, references in obsolete_host.items()
        }
        native_required = not (final and row["role"] == "ordinary")
        event = {
            "final": final,
            "native_required": native_required,
            "native_observed": len(previous_samples),
            "native_live": native_live,
            "host_observed": {name: len(refs) for name, refs in obsolete_host.items()},
            "host_live": host_live,
            "ordinary_scope": (
                "Finite13-draw comparator retains original native samples; "
                "native cached owners need not be reclaimed without GC. "
                "Bounded U/R and all host/checkpoint copies retain strict release."
                if not native_required
                else None
            ),
        }
        _json(output / f"release-{release_checks:03d}.json", event)
        release_checks += 1
        if (native_required and native_live) or any(host_live.values()):
            msg = "Obsolete native/host/checkpoint arrays survived publication"
            raise RuntimeError(msg)
        for references in obsolete_host.values():
            references.clear()

    class Observed(original):  # type: ignore[valid-type, misc]
        inside_warmup = False

        def __init__(self, *values: Any, **options: Any) -> None:
            lifecycle_event("mcmc_constructions")
            super().__init__(*values, **options)

        def warmup(self, *values: Any, **options: Any) -> None:
            if (
                charged["warmup_per_chain"]
                or row["maximum_warmup_per_chain"] < self.num_warmup
            ):
                msg = "Native warmup would exceed the fixed row budget"
                raise RuntimeError(msg)
            charged["warmup_per_chain"] += self.num_warmup
            self.inside_warmup = True
            try:
                super().warmup(*values, **options)
            finally:
                self.inside_warmup = False

        def run(self, *values: Any, **options: Any) -> None:
            if not self.inside_warmup:
                released()
                if (
                    charged["retained_per_chain"] + self.num_samples
                    > row["maximum_retained_per_chain"]
                ):
                    msg = "Native retained run would exceed its fixed row budget"
                    raise RuntimeError(msg)
                if self.post_warmup_state is None:
                    if (
                        charged["warmup_per_chain"]
                        or self.num_warmup > row["maximum_warmup_per_chain"]
                    ):
                        msg = "Implicit ordinary warmup exceeds the fixed row budget"
                        raise RuntimeError(msg)
                    charged["warmup_per_chain"] += self.num_warmup
                charged["retained_per_chain"] += self.num_samples
            call = len(observations)
            phase = "warmup" if self.inside_warmup else "native-run"
            event = {
                "call": call,
                "phase": phase,
                "num_samples": self.num_samples,
                "original_num_warmup": self.num_warmup,
                "charged_maximum_transitions": dict(charged),
                "has_init_params": options.get("init_params") is not None,
            }
            _json(output / f"native-{call:03d}-started.json", event)
            print(
                f"RESTART_PHASE_START {identity} {phase} {call}",
                file=sys.stderr,
                flush=True,
            )
            context.update(native_call=call, phase=phase)
            try:
                super().run(*values, **options)
            finally:
                context.update(native_call=None, phase="outside-native-run")
            jax.block_until_ready(
                (self.last_state, self._states_flat, self._states_grouped)
            )
            jax.effects_barrier()
            _save_state(output / f"native-{call:03d}-state", self.last_state)
            previous_samples.clear()
            previous_samples.extend(
                weakref.ref(value)
                for value in jax.tree_util.tree_leaves(
                    (self._states_flat, self._states_grouped)
                )
            )
            event["complete"] = True
            observations.append(event)
            _json(output / f"native-{call:03d}-completed.json", event)
            print(
                f"RESTART_PHASE_END {identity} {phase} {call}",
                file=sys.stderr,
                flush=True,
            )

    def checkpoint(store: Any, *values: Any, **options: Any) -> Any:
        artifact = checkpoint_write(store, *values, **options)
        candidate["checkpoint"] = artifact.model_dump(mode="json")
        return artifact

    def snapshot(posterior: Any, path: Any) -> None:
        snapshot_write(posterior, path)
        candidate["posterior_path"] = str(path)

    def barrier(store: Any, phase: str) -> None:
        if not _barrier_matches(row, phase, store):
            return
        if phase == "completion_committed":
            released()
        files = {}
        for name in ("baseline.json", "head.json", "completion.json"):
            path = store.root / name
            if path.exists():
                files[name] = {
                    "bytes": path.stat().st_size,
                    "sha256": old_storage._digest(path),
                }
        if "posterior_path" in candidate:
            path = Path(candidate["posterior_path"])
            candidate["posterior_sha256"] = old_storage._digest(path)
        _json(
            output / "barrier-written.json",
            {
                "row_id": identity,
                "pid": os.getpid(),
                "source_archive_sha256": archive_sha,
                "worker_identity_sha256": worker_sha,
                "phase": phase,
                "plan": plan.reference.model_dump(mode="json"),
                "store": str(store.root),
                "attempt": store._owner().model_dump(mode="json"),
                "generation": store.generation,
                "committed_draws": store.committed_draws,
                "baseline": store.baseline.model_dump(mode="json")
                if store.baseline
                else None,
                "terminal": store.terminal.model_dump(mode="json")
                if store.terminal
                else None,
                "candidate_artifacts": candidate,
                "published_files": files,
                "synthetic_stale_head": row["synthetic_head_fault"],
                "completed_native_calls": observations,
                "native_lifecycle": lifecycle,
                "charged_maximum_transitions": dict(charged),
            },
        )
        os.link(output / "barrier-written.json", output / "barrier-ready.json")
        old_storage._flush(output)
        print(f"RESTART_BARRIER_READY {identity} {phase}", file=sys.stderr, flush=True)
        # Only the external owner may acknowledge and signal this fresh worker.
        while True:
            time.sleep(0.1)

    def head(store: Any) -> None:
        if (
            row["synthetic_head_fault"]
            and store.generation == 2
            and not synthetic["omitted_head"]
        ):
            synthetic["omitted_head"] = True
            _json(
                output / "synthetic-stale-head.json",
                {
                    "row": identity,
                    "generation": 2,
                    "fault": (
                        "omit exactly one head replacement, then invoke production "
                        "recovery under the same owner"
                    ),
                    "plan": plan.reference.model_dump(mode="json"),
                },
            )
            store._recover()
        else:
            head_write(store)

    started = time.perf_counter()
    with (
        patch.object(infer, "MCMC", Observed),
        patch.object(infer, "NUTS", ObservedKernel),
        patch.object(codec, "_encode", encode),
        patch.object(codec, "_load_arrays", decode),
        patch.object(bounded, "_copy_batch", copy_batch),
        patch.object(storage._ResumableStore, "_write_checkpoint", checkpoint),
        patch.object(storage._ResumableStore, "_write_head", head),
        patch.object(storage._ResumableStore, "_event", barrier),
        patch.object(storage, "write_netcdf", snapshot),
    ):
        if row["role"] == "ordinary":
            fitted = fitting.fit_nuts(
                model,
                settings=settings,
                provenance=provenance,
                model_args=args,
                model_kwargs=kwargs,
            )
            host = _host(fitted.posterior)
            write_netcdf(host, output / "ordinary-posterior.nc")
            restored = load_netcdf(
                output / "ordinary-posterior.nc", expected=host.provenance
            )
            if not controls._equal(
                controls._posterior_arrays(restored), controls._posterior_arrays(host)
            ):
                msg = "Ordinary posterior snapshot changed exact numeric bytes"
                raise RuntimeError(msg)
            _save_state(output / "ordinary-final-state", fitted.native.last_state)
            result: dict[str, Any] = {
                "ordinary_snapshot": old_storage._digest(
                    output / "ordinary-posterior.nc"
                )
            }
            del fitted, host, restored
        else:
            completed = adapter.fit_nuts_resumable(
                model,
                settings=settings,
                plan=plan,
                root=store_root,
                model_args=args,
                model_kwargs=kwargs,
            )
            if row["role"] == "kill":
                msg = "Kill row returned without its required acknowledged barrier"
                raise RuntimeError(msg)
            if (
                row["role"] == "resume"
                and completed.resumed_from_draw != row["expected_committed_start"]
            ):
                msg = "Resume did not begin at the exact planned committed prefix"
                raise RuntimeError(msg)
            result = asdict(completed)
            result["store"] = completed.store.model_dump(mode="json")
    released(final=True)
    if (
        charged["warmup_per_chain"] > row["maximum_warmup_per_chain"]
        or charged["retained_per_chain"] > row["maximum_retained_per_chain"]
    ):
        msg = "Native execution exceeded fixed per-row transition bounds"
        raise RuntimeError(msg)
    result.update(
        row=identity,
        native_calls=observations,
        native_lifecycle=lifecycle,
        lifecycle_scope=(
            "Python construction/init/model tracing; not physical transition counts"
        ),
        charged_maximum_transitions=charged,
        wall_seconds=time.perf_counter() - started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        adequacy="not_assessed",
        interpretation=(
            "finite process-crash engineering only; no arbitrary power-loss, "
            "cross-version restart, global RSS or adequacy claim"
        ),
    )
    _json(output / "result.json", result)
    return result


def run(identity: str, output: Path, store_root: Path) -> dict[str, Any]:
    """Run once in a fresh owned output; preserve existing outputs on refusal."""
    output.mkdir(mode=0o700)
    try:
        return _run_owned(identity, output, store_root)
    except BaseException as error:
        _json(
            output / "failed.json",
            {
                "row": identity,
                "error": type(error).__name__,
                "reason": str(error),
                "traceback": traceback.format_exc(),
                "retry": False,
            },
        )
        raise


def main() -> None:
    """Retain a failed route without retrying or deleting any committed evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", choices=tuple(row["id"] for row in PLAN["rows"]))
    parser.add_argument("output", type=Path)
    parser.add_argument("store", type=Path)
    args = parser.parse_args()
    result = run(args.row, args.output, args.store)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
