"""Fixed-budget native bounded-collection controls; no application adequacy claim.

The sixteen planned execution routes require a new output directory.
Numeric evidence is lossless NPZ/netCDF; this command runs no memory campaign.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import resource
import sys
import tempfile
import time
import traceback
import weakref
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import numpy as np

# Native state/instrumentation has optional backend-defined types.
# Phase markers are retained compiler-attribution evidence on stderr.
# ruff: noqa: ANN401, SLF001, T201
from op_infer.adapters import numpyro as fitting
from op_infer.adapters import numpyro_store as collector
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
    Coordinate,
    LikelihoodTargetReference,
    Provenance,
    Qualification,
)
from op_infer.rng import RandomKey


def _json(path: Path, value: object) -> None:
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def _ref(text: str) -> ArtifactReference:
    return ArtifactReference.from_bytes(text.encode(), kind="bounded-native-control")


def _model(loc: Any, *, scale: Any, square: bool = False) -> None:
    """Native Normal target; optional derived site needs the excluded latent."""
    numpyro = importlib.import_module("numpyro")
    dist = importlib.import_module("numpyro.distributions")
    distribution = (
        dist.Normal(loc, scale)
        if loc.ndim == 0
        else dist.MultivariateNormal(loc, covariance_matrix=scale)
    )
    value = numpyro.sample("theta", distribution)
    if square:
        numpyro.deterministic("square", value * value)


def _case(  # noqa: PLR0913 -- fixed prospective experiment controls
    kind: str,
    chains: int,
    *,
    initialization: str = "uniform",
    total: int = 13,
    warmup: int = 32,
    seed: int = 14,
) -> tuple[Any, ...]:
    vector = kind == "correlated"
    dims = ("component",) if vector else ()
    square = initialization != "uniform"
    init: Any = fitting.UniformInitialization(radius=2.0)
    if initialization == "median":
        init = fitting.MedianInitialization(num_samples=5)
    elif initialization == "value":
        init = fitting.ValueInitialization(
            values=(fitting.InitialValue(name="theta", value=0.1),)
        )
    settings = fitting.NutsSettings(
        key=RandomKey(seed=seed, stream="bounded-native-qualification"),
        sites=(fitting.SiteLayout(name="theta", dims=dims),)
        + ((fitting.SiteLayout(name="square", dims=dims),) if square else ()),
        coordinates=(Coordinate(name="component", labels=("a", "b")),)
        if vector
        else (),
        retain_sites=("square",) if square else None,
        initialization=init,
        enable_x64=True,
        num_chains=chains,
        num_samples=total,
        num_warmup=warmup,
    )
    args = (np.asarray([0.2, -0.4]) if vector else np.asarray(0.2),)
    kwargs = {
        "scale": np.asarray([[1.0, 0.7], [0.7, 1.5]]) if vector else np.asarray(1.3),
        "square": square,
    }
    target = _ref(f"native {kind} Normal; location/scale explicit; square={square}")
    provenance = Provenance(
        schema_version=1,
        prior=target,
        design=_ref("no observed data"),
        simulator=_ref(Path(__file__).read_text()),
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Finite engineering controls only",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="reference_fit",
        estimator_settings=settings.reference,
        backend_versions=fitting.numpyro_backend_versions(),
        commit=_ref(Path(__file__).read_text()),
    )
    return settings, args, kwargs, provenance


def _plan(  # noqa: PLR0913 -- explicit settings/input/provenance/dispatch bindings
    settings: Any,
    args: Any,
    kwargs: Any,
    provenance: Any,
    chunk: int,
    *,
    dispatch: Literal["compiled", "native_host"] = "compiled",
) -> PosteriorStorePlan:
    retained = fitting._retained(settings)
    used = {dim for site in retained for dim in site.dims}
    return PosteriorStorePlan(
        fit_id="bounded-native-finite-control",
        provenance=provenance,
        model_arguments=collector.numpyro_model_arguments_reference(args, kwargs),
        members=Coordinate(name="chain", labels=tuple(range(settings.num_chains))),
        draws=DrawRange(start=0, stop=settings.num_samples),
        events=tuple(item for item in settings.coordinates if item.name in used),
        variables=tuple(
            VariableLayout(
                group="posterior", name=site.name, dims=site.dims, dtype="<f8"
            )
            for site in retained
        )
        + tuple(
            VariableLayout(group="sample_stats", name=name, dtype=dtype)
            for name, dtype in (
                ("accept_prob", "<f8"),
                ("diverging", "|b1"),
                ("num_steps", "<i8"),
                ("potential_energy", "<f8"),
                ("energy", "<f8"),
            )
        ),
        collection=CollectionPolicy(
            chunk_size=chunk,
            implementation=(
                collector.numpyro_collection_reference()
                if dispatch == "compiled"
                else collector.numpyro_host_collection_reference()
            ),
        ),
    )


def _numeric(value: Any) -> Any:
    jax = importlib.import_module("jax")
    if hasattr(value, "dtype") and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    ):
        value = jax.random.key_data(value)
    return np.array(value, copy=True)


def _state(value: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    jax = importlib.import_module("jax")
    leaves, tree = jax.tree_util.tree_flatten_with_path(value)
    return (
        {
            f"leaf_{index:03}": _numeric(item)
            for index, (_path, item) in enumerate(leaves)
        },
        {
            "tree": str(tree),
            "leaves": [
                {
                    "path": jax.tree_util.keystr(path),
                    "type": type(item).__name__,
                    "shape": list(np.shape(item)),
                    "logical_dtype": str(getattr(item, "dtype", type(item).__name__)),
                    "rng_implementation": str(jax.random.key_impl(item))
                    if hasattr(item, "dtype")
                    and jax.dtypes.issubdtype(item.dtype, jax.dtypes.prng_key)
                    else None,
                }
                for path, item in leaves
            ],
        },
    )


def _save_state(path: Path, value: Any) -> dict[str, Any]:
    arrays, structure = _state(value)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    result = {
        "structure": structure,
        "leaves": {
            name: {"shape": list(value.shape), "dtype": value.dtype.str}
            for name, value in arrays.items()
        },
    }
    _json(path.with_suffix(".json"), result)
    return result


def _posterior_arrays(posterior: Any) -> dict[str, Any]:
    return {
        f"{group}__{item.name}": np.array(item.values, copy=True)
        for group, variables in (
            ("posterior", posterior.draws),
            ("sample_stats", posterior.sample_stats),
        )
        for item in variables
    }


def _equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return set(left) == set(right) and all(
        left[key].dtype == right[key].dtype
        and left[key].shape == right[key].shape
        and left[key].tobytes() == right[key].tobytes()
        for key in left
    )


def _equal_state(left: Any, right: Any) -> bool:
    return left[1] == right[1] and _equal(left[0], right[0])


def _cache_identity(native: Any) -> tuple[Any, ...]:
    return (
        id(native.sampler),
        *(
            (
                id(getattr(native, name)),
                tuple(
                    (id(key), id(value)) for key, value in getattr(native, name).items()
                ),
            )
            for name in ("_cache", "_init_state_cache")
        ),
    )


def _bounded(  # noqa: PLR0913 -- explicit native lifecycle boundaries
    output: Path,
    settings: Any,
    args: Any,
    kwargs: Any,
    plan: PosteriorStorePlan,
    *,
    dispatch: Literal["compiled", "native_host"] = "compiled",
) -> tuple[Any, Any, Any, list[Any]]:
    """Observe native state/lifetimes without retaining past sample batches."""
    jax = importlib.import_module("jax")
    infer = importlib.import_module("numpyro.infer")
    original = infer.MCMC
    copy_batch = collector._copy_batch
    previous: list[Any] = []
    common: list[Any] = []
    final: dict[str, Any] = {}
    observations: list[Any] = []
    cache_layout: list[Any] = []

    def copied(*values: Any, **options: Any) -> Any:
        posterior = copy_batch(*values, **options)
        previous.extend(
            weakref.ref(item.values)
            for item in (*posterior.draws, *posterior.sample_stats)
        )
        return posterior

    class Observed(original):  # type: ignore[valid-type, misc]
        observing_warmup = False

        def warmup(self, *values: Any, **options: Any) -> None:
            print(
                f"NATIVE_PHASE_START {dispatch} bounded-warmup {output.name}",
                file=sys.stderr,
                flush=True,
            )
            self.observing_warmup = True
            try:
                super().warmup(*values, **options)
            finally:
                self.observing_warmup = False
            jax.block_until_ready(self.post_warmup_state)
            jax.effects_barrier()
            print(
                f"NATIVE_PHASE_END {dispatch} bounded-warmup {output.name}",
                file=sys.stderr,
                flush=True,
            )
            common.append(self.post_warmup_state)
            cache_layout.append(_cache_identity(self))
            _save_state(output / "post-warmup-state", self.post_warmup_state)
            previous.extend(
                weakref.ref(item)
                for item in jax.tree_util.tree_leaves(
                    (self._states_flat, self._states_grouped)
                )
            )

        def run(self, *values: Any, **options: Any) -> None:
            if self.observing_warmup:
                super().run(*values, **options)
                return
            gc.collect()
            if any(item() is not None for item in previous):
                msg = "Previous native or host sample batch remains reachable"
                raise RuntimeError(msg)
            previous.clear()
            print(
                f"NATIVE_PHASE_START {dispatch} "
                f"bounded-chunk-{len(observations)} {output.name}",
                file=sys.stderr,
                flush=True,
            )
            super().run(*values, **options)
            jax.block_until_ready(
                (self.last_state, self._states_flat, self._states_grouped)
            )
            jax.effects_barrier()
            print(
                f"NATIVE_PHASE_END {dispatch} "
                f"bounded-chunk-{len(observations)} {output.name}",
                file=sys.stderr,
                flush=True,
            )
            if _cache_identity(self) != cache_layout[0]:
                msg = "Fixed-input native sampler/cache identities changed or grew"
                raise RuntimeError(msg)
            arrays = jax.tree_util.tree_leaves(
                (self._states_flat, self._states_grouped)
            )
            shapes = [list(item.shape) for item in arrays]
            expected = self.num_samples
            if any(
                item.shape[(1 if self.num_chains > 1 else 0)] != expected
                for item in arrays
            ):
                msg = "Visible native sample buffer exceeds the current chunk"
                raise RuntimeError(msg)
            previous.extend(weakref.ref(item) for item in arrays)
            observations.append(
                {
                    "chunk": expected,
                    "shapes": shapes,
                    "native_cache": len(self._cache),
                    "init_cache": len(self._init_state_cache),
                    "dispatch": dispatch,
                    "effective_progress_bar": self.progress_bar,
                }
            )
            if len({item["chunk"] for item in observations}) > 2:
                msg = "More than regular/final native collection shapes"
                raise RuntimeError(msg)
            final["state"] = _state(self.last_state)
            _save_state(output / f"state-after-{len(observations):03}", self.last_state)

    with (
        patch.object(infer, "MCMC", Observed),
        patch.object(collector, "_copy_batch", copied),
    ):
        result = collector.fit_nuts_to_store(
            _model,
            settings=settings,
            plan=plan,
            root=output / "store",
            model_args=args,
            model_kwargs=kwargs,
            dispatch=dispatch,
        )
    gc.collect()
    if any(item() is not None for item in previous):
        msg = "Final sample batch survives completed collection"
        raise RuntimeError(msg)
    _json(output / "lifecycle.json", observations)
    _json(
        output / "result.json",
        {
            "store": json.loads(result.store.model_dump_json()),
            "shards": result.shards,
            "draws_per_chain": result.draws_per_chain,
            "divergences_per_chain": result.divergences_per_chain,
            "nonfinite_values": result.nonfinite_values,
            "nonfinite_statistics": result.nonfinite_statistics,
            "initialization_warmup_seconds": result.initialization_warmup_seconds,
            "sampling_seconds": result.sampling_seconds,
            "host_copy_seconds": result.host_copy_seconds,
            "publication_seconds": result.publication_seconds,
            "adequacy_status": result.adequacy_status,
        },
    )
    return result, common[0], final["state"], observations


def _save_ledger(output: Path, ledger: list[dict[str, Any]]) -> None:
    """Keep immutable ledger snapshots and atomically replace only their head."""
    data = (json.dumps(ledger, indent=2, allow_nan=False) + "\n").encode()
    snapshots = output / "route-ledger-snapshots"
    snapshots.mkdir(exist_ok=True)
    payload = snapshots / (hashlib.sha256(data).hexdigest() + ".json")
    if payload.exists():
        if payload.read_bytes() != data:
            msg = "Ledger content identity collision"
            raise RuntimeError(msg)
    else:
        with payload.open("xb") as saved:
            saved.write(data)
            saved.flush()
            os.fsync(saved.fileno())
    descriptor, name = tempfile.mkstemp(dir=output, prefix="ledger-", suffix=".tmp")
    scratch = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as temporary:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        scratch.replace(output / "route-ledger.json")
    finally:
        scratch.unlink(missing_ok=True)


def _planned_routes() -> list[dict[str, Any]]:
    """Retain all sixteen route IDs even when setup or a prior route fails."""
    return [
        {
            "route_id": f"case-{case}/{role}",
            "case": case,
            "role": role,
            "status": "not_run",
        }
        for case in range(6)
        for role in (
            ("ordinary", "bounded", "common-state")
            if case < 4
            else ("ordinary", "bounded")
        )
    ]


def _correctness(  # noqa: C901, PLR0912, PLR0915 -- fixed six-case route and failure ledger
    output: Path, dispatch: Literal["compiled", "native_host"] = "compiled"
) -> dict[str, Any]:
    jax = importlib.import_module("jax")
    infer = importlib.import_module("numpyro.infer")
    cases = [
        (kind, chains, "uniform")
        for kind in ("scalar", "correlated")
        for chains in (1, 2)
    ] + [("scalar", 1, name) for name in ("median", "value")]
    records = []
    routes = 0
    ledger = _planned_routes()

    def route_status(case_id: int, role: str, status: str) -> None:
        entry = next(
            item for item in ledger if item["case"] == case_id and item["role"] == role
        )
        entry["status"] = status
        _save_ledger(output, ledger)

    for index, (kind, chains, initialization) in enumerate(cases):
        case = output / f"case-{index}"
        try:
            case.mkdir()
            settings, args, kwargs, provenance = _case(
                kind,
                chains,
                initialization=initialization,
                total=13 if index < 4 else 8,
                warmup=32 if index < 4 else 16,
                seed=14 if index < 4 else 71,
            )
            plan = _plan(settings, args, kwargs, provenance, 4, dispatch=dispatch)
            _json(case / "plan.json", json.loads(plan.model_dump_json()))
            # Always execute the ordinary seeded route.
            route_status(index, "ordinary", "attempted")
            routes += 1
            print(
                f"NATIVE_PHASE_START compiled ordinary {case.name}",
                file=sys.stderr,
                flush=True,
            )
            ordinary = fitting.fit_nuts(
                _model,
                settings=settings,
                provenance=provenance,
                model_args=args,
                model_kwargs=kwargs,
            )
            print(
                f"NATIVE_PHASE_END compiled ordinary {case.name}",
                file=sys.stderr,
                flush=True,
            )
            route_status(index, "ordinary", "completed")
            ordinary_arrays = _posterior_arrays(ordinary.posterior)
            ordinary_state = _state(ordinary.native.last_state)
            _save_state(case / "ordinary-final-state", ordinary.native.last_state)
            np.savez_compressed(case / "ordinary.npz", **ordinary_arrays)
            del ordinary
            route_status(index, "bounded", "attempted")
            routes += 1
            result, common, bounded_state, observations = _bounded(
                case, settings, args, kwargs, plan, dispatch=dispatch
            )
            route_status(index, "bounded", "completed")
            # Explicit materialization budget: thirteen/eight engineering draws.
            pieces: dict[str, list[Any]] = {}
            for shard in iter_posterior_shards(
                result.store, expected=plan, root=case / "store"
            ):
                for name, array in _posterior_arrays(shard).items():
                    pieces.setdefault(name, []).append(array)
            bounded_arrays: dict[str, Any] = {
                name: np.concatenate(arrays, axis=1) for name, arrays in pieces.items()
            }
            np.savez_compressed(case / "bounded.npz", **bounded_arrays)
            checks = {
                "ordinary_draws_statistics": _equal(ordinary_arrays, bounded_arrays),
                "ordinary_final_state_rng": _equal_state(ordinary_state, bounded_state),
                "chunk_sequence": [item["chunk"] for item in observations]
                == ([4, 4, 4, 1] if index < 4 else [4, 4]),
            }
            if index < 4:
                # Always execute common-state control, even when seeded parity is false.
                route_status(index, "common-state", "attempted")
                routes += 1
                native = infer.MCMC(
                    infer.NUTS(
                        _model,
                        target_accept_prob=settings.target_accept_prob,
                        max_tree_depth=settings.max_tree_depth,
                        dense_mass=settings.dense_mass,
                        init_strategy=fitting._init_strategy(infer, settings),
                    ),
                    num_warmup=settings.num_warmup,
                    num_samples=13,
                    num_chains=chains,
                    chain_method="sequential",
                    progress_bar=False,
                )
                native.post_warmup_state = common
                print(
                    f"NATIVE_PHASE_START compiled common-state {case.name}",
                    file=sys.stderr,
                    flush=True,
                )
                native.run(
                    common.rng_key,
                    *args,
                    extra_fields=fitting._extra_fields(settings),
                    **kwargs,
                )
                jax.block_until_ready(native.last_state)
                jax.effects_barrier()
                print(
                    f"NATIVE_PHASE_END compiled common-state {case.name}",
                    file=sys.stderr,
                    flush=True,
                )
                continuation: dict[str, Any] = {
                    **{
                        f"posterior__{name}": np.array(value, copy=True)
                        for name, value in native.get_samples(
                            group_by_chain=True
                        ).items()
                    },
                    **{
                        f"sample_stats__{name}": np.array(value, copy=True)
                        for name, value in native.get_extra_fields(
                            group_by_chain=True
                        ).items()
                    },
                }
                np.savez_compressed(
                    case / "common-state-continuation.npz", **continuation
                )
                _save_state(case / "continuation-final-state", native.last_state)
                checks.update(
                    common_state_draws_statistics=_equal(continuation, bounded_arrays),
                    common_state_final_rng=_equal_state(
                        _state(native.last_state), bounded_state
                    ),
                )
                del native
                route_status(index, "common-state", "completed")
            record = {
                "case": index,
                "kind": kind,
                "chains": chains,
                "initialization": initialization,
                "checks": checks,
                "passed": all(checks.values()),
            }
            del common, pieces, bounded_arrays, ordinary_arrays
        except Exception as error:  # noqa: BLE001 -- retain every failed planned route
            for entry in ledger:
                if entry["case"] == index:
                    if entry["status"] == "attempted":
                        entry["status"] = "failed"
                    elif entry["status"] == "not_run":
                        entry["status"] = "not_run_after_fatal_error"
            _save_ledger(output, ledger)
            record = {
                "case": index,
                "kind": kind,
                "chains": chains,
                "initialization": initialization,
                "passed": False,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
        _json(case / "receipt.json", record)
        records.append(record)
        if dispatch == "native_host" and "error" in record:
            for entry in ledger:
                if entry["status"] == "not_run":
                    entry["status"] = "not_run_after_fatal_error"
            _save_ledger(output, ledger)
            for remaining, (rest_kind, rest_chains, rest_initialization) in enumerate(
                cases[index + 1 :], start=index + 1
            ):
                missing = {
                    "case": remaining,
                    "kind": rest_kind,
                    "chains": rest_chains,
                    "initialization": rest_initialization,
                    "passed": False,
                    "status": "not_run_after_fatal_error",
                    "planned_routes": 3 if remaining < 4 else 2,
                }
                records.append(missing)
                _json(output / f"case-{remaining}-not-run.json", missing)
            break
    return {
        "dispatch": dispatch,
        "planned_cases": 6,
        "planned_execution_routes": 16,
        "attempted_execution_routes": routes,
        "route_ledger": ledger,
        "cases": records,
        "passed": routes == 16 and all(item["passed"] for item in records),
    }


def main() -> None:
    """Run one immutable finite qualification command with explicit evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--dispatch", choices=("compiled", "native_host"), default="compiled"
    )
    options = parser.parse_args()
    options.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    output = options.output
    started = time.perf_counter()
    try:
        _save_ledger(output, _planned_routes())
        metadata = {
            "command": sys.argv,
            "dispatch": options.dispatch,
            "python": platform.python_version(),
            "versions": {
                name: importlib.metadata.version(name)
                for name in (
                    "numpyro",
                    "jax",
                    "jaxlib",
                    "numpy",
                    "arviz-base",
                    "netCDF4",
                    "tqdm",
                )
            },
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "environment": {
                key: value
                for key, value in os.environ.items()
                if key.startswith(
                    ("JAX_", "XLA_", "OMP_", "OPENBLAS_", "MKL_", "TQDM_")
                )
            },
            "scope": "finite engineering controls; no adequacy or restart/RSS claim",
        }
        _json(output / "execution.json", metadata)
        (
            collector.numpyro_collection_reference()
            if options.dispatch == "compiled"
            else collector.numpyro_host_collection_reference()
        )
        settings, args, kwargs, provenance = _case("scalar", 1)
        # Filesystem/owner/availability preflight before any native model route.
        with PosteriorStore(
            output / "filesystem-preflight",
            _plan(settings, args, kwargs, provenance, 4, dispatch=options.dispatch),
        ):
            pass
        jax = importlib.import_module("jax")
        with jax.enable_x64():
            result = _correctness(output, options.dispatch)
        result.update(
            wall_seconds=time.perf_counter() - started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        _json(output / "qualification.json", result)
    except Exception as error:
        ledger_path = output / "route-ledger.json"
        ledger = json.loads(ledger_path.read_text())
        for entry in ledger:
            if entry["status"] == "not_run":
                entry["status"] = "not_run_after_fatal_preflight"
        _save_ledger(output, ledger)
        _json(
            output / "failed.json",
            {
                "passed": False,
                "error": repr(error),
                "traceback": traceback.format_exc(),
                "planned_execution_routes": 16,
            },
        )
        raise
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
