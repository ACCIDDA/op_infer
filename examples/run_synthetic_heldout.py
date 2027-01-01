"""One fixed held-out SBC/new-unit row; never train, retry or spawn a process."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import jax
import numpy as np
from run_synthetic_smoke import _host_posterior, _require_runtime, _snapshot
from synthetic_heldout_contracts import PLAN as HELDOUT
from synthetic_heldout_contracts import (
    PLAN_PATH,
    PhaseLedger,
    addressed,
    array_reference,
    batches,
    disjoint_addresses,
    prepared_sbc,
    promote_population,
    rank_inputs,
    require_carrier,
    require_key,
    runner_key,
)
from synthetic_ode import (
    CHANNELS,
    PRIOR,
    UNITS,
    make_problem,
    reference,
    x64_context,
)
from synthetic_ode_smoke import ProposalGuard, synchronize
from synthetic_smoke_data import (
    POPULATION_NAMES,
    SOURCE_NAMES,
    file_digest,
    generate_cohort,
    load_cohort,
    save_cohort,
    save_numeric,
    write_record,
)

from op_infer.adapters import sbi as native
from op_infer.adapters.arviz import load_netcdf
from op_infer.observe import CensoredNormalObservation
from op_infer.posterior import ArtifactReference, Posterior, Provenance
from op_infer.priors import JointPrior
from op_infer.sbc import SBCFit

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from op_infer.rng import RandomKey

# Fixed native example boundaries, exact record metadata and serial host batches.
# Failure envelopes deliberately include phase-specific preflights.
# ruff: noqa: ANN401, SLF001, T201, TRY301


def source_reference() -> ArtifactReference:
    """Bind original generative sources and every new held-out composition file."""
    names = (
        *SOURCE_NAMES,
        "synthetic_heldout_contracts.py",
        "synthetic_heldout_plan.json",
        "run_synthetic_heldout.py",
    )
    return reference(
        {name: file_digest(Path(__file__).with_name(name)) for name in names},
        "synthetic-heldout-source-v1",
    )


def _resources() -> dict[str, Any]:
    group = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    root = Path("/sys/fs/cgroup") / group.lstrip("/")
    limits = {
        name: (root / name).read_text().strip()
        for name in ("memory.max", "memory.swap.max", "cpu.max")
    }
    if (
        limits
        != {
            "memory.max": "8589934592",
            "memory.swap.max": "0",
            "cpu.max": "400000 100000",
        }
        or len(os.sched_getaffinity(0)) != 4
    ):
        msg = "Held-out rows require four CPUs,8GiB,zero swap in an owned fresh process"
        raise RuntimeError(msg)
    return {
        "cgroup": group,
        "limits": limits,
        "affinity": sorted(os.sched_getaffinity(0)),
    }


def fresh_provenance(  # noqa: PLR0913, PLR0917 -- explicit derivation inputs
    problem: Any,
    original: Provenance,
    native_provenance: Provenance,
    features: NDArray[np.float64],
    key: RandomKey,
    model: ArtifactReference,
) -> Provenance:
    """Bind every fresh-cohort contract and immutable training identity."""
    base: Provenance = problem.model.forward.provenance
    prior = JointPrior(
        parameters=tuple(p for p in PRIOR.parameters if p.name in POPULATION_NAMES)
    )
    intended = reference(
        {
            "joint": base.target.intended.model_dump(mode="json"),
            "population_prior": prior.reference.model_dump(mode="json"),
            "marginalized": "four independent Normal individual effects",
            "fresh_cohort": base.design.model_dump(mode="json"),
        },
        "synthetic-heldout-population-target-v1",
    )
    evaluated = reference(
        {
            "intended": intended.model_dump(mode="json"),
            "joint_discrete": base.target.evaluated.model_dump(mode="json"),
            "model": model.model_dump(mode="json"),
            "training_provenance": original.model_dump(mode="json"),
            "condition_float64": array_reference(features),
            "condition_float32": array_reference(features.astype(np.float32)),
            "key": key.model_dump(mode="json"),
            "plan_sha256": file_digest(PLAN_PATH),
        },
        "synthetic-heldout-learned-approximation-v1",
    )
    provenance = base.model_copy(
        update={
            "prior": prior.reference,
            "target": base.target.model_copy(
                update={
                    "intended": intended,
                    "evaluated": evaluated,
                    "qualification": base.target.qualification.model_copy(
                        update={
                            "scope": intended,
                            "reason": (
                                "Unconverged learned marginal approximation; "
                                "adequacy unassessed"
                            ),
                        }
                    ),
                }
            ),
            "simulator": reference(
                {
                    "joint_generator": base.simulator.model_dump(mode="json"),
                    "fresh_cohort": base.design.model_dump(mode="json"),
                    "full_prior": PRIOR.reference.model_dump(mode="json"),
                },
                "synthetic-heldout-population-generator-v1",
            ),
            "commit": source_reference(),
            "estimator_stage": "reporting",
            "estimator_settings": reference(
                {
                    "derived_evaluated": evaluated.model_dump(mode="json"),
                    "native_reporting": native_provenance.model_dump(mode="json"),
                },
                "synthetic-heldout-reporting-v1",
            ),
            "backend_versions": native_provenance.backend_versions,
        }
    )
    return Provenance.model_validate_json(provenance.model_dump_json())


def _native_reporting_provenance(fit: Any, features: Any, key: RandomKey) -> Provenance:
    """Reuse the exact adapter member reference and prospective sampling metadata."""
    references = {
        "ensemble": native._ensemble_reference((fit,)).model_dump(mode="json"),
        "sample_key": key.model_dump(mode="json"),
        "per_seed": 256,
        "condition": hashlib.sha256(features.astype(np.float32).tobytes()).hexdigest(),
    }
    original: Provenance = fit.provenance
    return original.model_copy(
        update={
            "estimator_stage": "reporting",
            "estimator_settings": ArtifactReference.from_bytes(
                json.dumps(references, sort_keys=True).encode(),
                kind="sbi-reporting-samples-v1",
            ),
        }
    )


def _load_inputs(model_directory: Path, observed_path: Path) -> tuple[Any, ...]:
    _require_runtime()
    for name in (
        "torch",
        "sbi",
        "arviz_base",
        "arviz_stats.base",
        "netCDF4",
        "trade_study",
    ):
        importlib.import_module(name)
    for name, digest in HELDOUT["original_model_files_sha256"].items():
        if file_digest(model_directory / name) != digest:
            msg = (
                "Held-out work requires exactly the retained immutable model/bank/split"
            )
            raise ValueError(msg)
    original = Provenance.model_validate_json(
        (model_directory / "provenance.json").read_text()
    )
    settings = native.NpeSettings.model_validate_json(
        (model_directory / "settings.json").read_text()
    )
    fit = native.load_npe(model_directory / "model.pt", expected=original)
    if fit.settings != settings:
        msg = "Retained model architecture/settings changed"
        raise ValueError(msg)
    observed = load_cohort(observed_path, HELDOUT["observed_sha256"])
    features = observed.features(
        columns=dict.fromkeys(CHANNELS, ("status", "lower_limit"))
    )
    if not np.isfinite(features).all():
        msg = "Observed equality-control feature matrix must be entirely finite"
        raise ValueError(msg)
    return original, fit, observed, features


def _generate(  # noqa: PLR0913, PLR0917 -- exact call and adverse-evidence destination
    problem: Any,
    forward: Any,
    theta: Any,
    key: RandomKey,
    guard: ProposalGuard,
    failure_path: Path,
) -> tuple[Any, dict[str, Any]]:
    captured: dict[str, Any] = {"theta": np.asarray(theta, dtype=np.float64)}
    sample_original = CensoredNormalObservation.sample
    censor_original = CensoredNormalObservation.censor
    sampled_channels: list[str] = []

    def sampled(law: Any, latent: Any, noise_key: RandomKey, **options: Any) -> Any:
        channel = noise_key.stream.rsplit("/", 1)[-1]
        if channel not in CHANNELS or channel in sampled_channels:
            msg = "Generation requires exactly one unchanged call per noise channel"
            raise RuntimeError(msg)
        value = sample_original(law, latent, noise_key, **options)
        sampled_channels.append(channel)
        captured[f"{channel}_noise_mean"] = latent
        captured[f"{channel}_noise_raw"] = value
        return value

    def censored(readings: Any, **options: Any) -> Any:
        result = censor_original(readings, **options)
        if sampled_channels:
            channel = sampled_channels[-1]
            captured[f"{channel}_noise_reported"] = result[0]
            captured[f"{channel}_noise_status"] = result[1]
        return result

    def observed_forward(value: Any) -> Any:
        result = forward(value)
        captured["forward_values"], captured["forward_flags"] = result
        return result

    try:
        with (
            patch.object(CensoredNormalObservation, "sample", sampled),
            patch.object(CensoredNormalObservation, "censor", staticmethod(censored)),
        ):
            cohort, raw = generate_cohort(problem, observed_forward, theta, key, guard)
    except BaseException:
        secondary = None
        try:
            synchronize(tuple(captured.values()))
        except BaseException as drain_error:  # noqa: BLE001 -- preserve original
            secondary = f"{type(drain_error).__name__}: {traceback.format_exc()}"
        save_numeric(
            failure_path, {name: np.asarray(value) for name, value in captured.items()}
        )
        write_record(
            failure_path.with_suffix(".json"),
            {
                "key": key.model_dump(mode="json"),
                "npz_sha256": file_digest(failure_path),
                "secondary_drain_error": secondary,
                "retry": False,
            },
        )
        raise
    captured.clear()
    for name in CHANNELS:
        raw[f"{name}_realized_reading_minus_mean"] = (
            raw[f"{name}_raw"] - raw[f"{name}_mean"]
        )
    return cohort, raw


def _condition_observed(fit: Any, features: Any, key: RandomKey, output: Path) -> Any:
    """Observe one unchanged native call and retain raw nonfinite output on refusal."""
    torch = importlib.import_module("torch")
    original_sample = fit.estimator.sample
    native_calls = 0

    def sample(*values: Any, **options: Any) -> Any:
        nonlocal native_calls
        if native_calls:
            msg = "A fixed row permits only one native estimator sample call"
            raise RuntimeError(msg)
        native_calls += 1
        value = original_sample(*values, **options)
        finite = bool(torch.isfinite(value).all())
        if not finite:
            save_numeric(
                output / "invalid-native-draws.npz",
                {
                    "native_unreshaped": value.detach().cpu().numpy(),
                },
            )
        write_record(
            output / "native-sample-observation.json",
            {
                "native_calls": native_calls,
                "finite": finite,
                "native_shape": list(value.shape),
                "native_dtype": str(value.dtype),
                "key": key.model_dump(mode="json"),
                "behavior": (
                    "original tensor returned unchanged; "
                    "native adapter retains its guard"
                ),
            },
        )
        return value

    write_record(
        output / "conditional-attempt.json",
        {
            "key": key.model_dump(mode="json"),
            "draws": 256,
            "condition": array_reference(features),
            "native_calls_maximum": 1,
        },
    )
    with patch.object(fit.estimator, "sample", sample):
        posterior = native.NpeEnsemble((fit,)).sample(
            torch.from_numpy(features),
            per_seed=256,
            key=key,
        )
    if native_calls != 1:
        msg = "Native sample observation boundary was not exercised exactly once"
        raise RuntimeError(msg)
    return posterior


def _projection_arrays(cohort: Any, raw: dict[str, Any]) -> dict[str, Any]:
    return {
        **raw,
        "new_unit_slot": np.arange(4, dtype=np.int64),
        **{
            f"{name}_{field}": (
                cohort.values[name]
                if field == "values"
                else cohort.cell_data[name]["status"]
            )
            for name in CHANNELS
            for field in ("values", "status")
        },
    }


def _read_draw(directory: Path, mode: str, draw: int) -> dict[str, Any]:
    group = next(group for group in batches(mode) if draw in group)
    path = directory / f"{mode}-{min(group):02d}-{max(group):02d}.npz"
    with np.load(path, allow_pickle=False) as arrays:
        ids = arrays["draw_ids"].tolist()
        return {
            name: np.array(arrays[name][ids.index(draw)], copy=True)
            for name in arrays.files
            if name != "draw_ids"
        }


def _project(  # noqa: C901, PLR0913, PLR0917 -- finite source/data/key/ledger contract
    identity: int,
    output: Path,
    population: NDArray[np.float64],
    problem: Any,
    forward: Any,
    guard: ProposalGuard,
    ledger: PhaseLedger,
    design: dict[str, Any],
    calls: dict[str, int],
) -> None:
    directory = output / "projections"
    directory.mkdir()
    for mode in ("primary", "parity"):
        for group in batches(mode):
            payload: dict[str, Any] = {}
            for position, draw in enumerate(group):
                phase = f"{mode}/{draw}"
                ledger.start(phase)
                if calls["four_unit_forward"] >= 33:
                    msg = "Held-out row exceeded its prospective33 forward-call cap"
                    raise RuntimeError(msg)
                effects = addressed("new_unit_effects", identity, draw)
                noise = addressed("new_unit_observation", identity, draw)
                eta = effects.numpy_generator().normal(size=4)
                theta = np.concatenate(
                    (population[draw, :2], eta, population[draw, 2:3])
                )
                calls["four_unit_forward"] += 1
                try:
                    cohort, raw = _generate(
                        problem,
                        forward,
                        theta,
                        noise,
                        guard,
                        directory / f"failed-forward-{mode}-{draw:02d}.npz",
                    )
                except BaseException:
                    if payload:
                        partial = {
                            name: values[:position] for name, values in payload.items()
                        }
                        partial["draw_ids"] = np.asarray(
                            group[:position], dtype=np.int64
                        )
                        failed_path = (
                            directory / f"failed-partial-{mode}-{min(group):02d}.npz"
                        )
                        save_numeric(failed_path, partial)
                        write_record(
                            failed_path.with_suffix(".json"),
                            {
                                "completed_forward_ids": group[:position],
                                "failed_draw_id": draw,
                                "npz_sha256": file_digest(failed_path),
                                "shared_design": design,
                                "publication": (
                                    "partial failed batch, never full phase completion"
                                ),
                            },
                        )
                    raise
                values = _projection_arrays(cohort, raw)
                if not payload:
                    payload = {
                        name: np.empty((len(group), *value.shape), dtype=value.dtype)
                        for name, value in values.items()
                    }
                for name, value in values.items():
                    payload[name][position] = value
                del cohort, raw, values
            payload["draw_ids"] = np.asarray(group, dtype=np.int64)
            path = directory / f"{mode}-{min(group):02d}-{max(group):02d}.npz"
            save_numeric(path, payload)
            write_record(
                path.with_suffix(".json"),
                {
                    "row": identity,
                    "mode": mode,
                    "draw_ids": group,
                    "npz_sha256": file_digest(path),
                    "shared_design": design,
                    "new_unit_ids": HELDOUT["new_unit_ids"],
                    "numeric_unit_slots": [0, 1, 2, 3],
                    "generator_slot_ids": UNITS,
                    "semantics": (
                        "new exchangeable units; no original-unit conditional forecast"
                    ),
                    "precision": (
                        "exact float32 population values promoted tofloat64; "
                        "no precision recovery"
                    ),
                    "keys": [
                        {
                            "draw_id": draw,
                            "effects": addressed(
                                "new_unit_effects", identity, draw
                            ).model_dump(mode="json"),
                            "observation": addressed(
                                "new_unit_observation", identity, draw
                            ).model_dump(mode="json"),
                        }
                        for draw in group
                    ],
                },
            )
            with np.load(path, allow_pickle=False) as restored:
                if set(restored.files) != set(payload) or any(
                    array_reference(restored[n]) != array_reference(value)
                    for n, value in payload.items()
                ):
                    msg = "Published projection batch changed exact dtype/shape/bytes"
                    raise RuntimeError(msg)
            del payload
            for draw in group:
                ledger.finish(f"{mode}/{draw}")
    for draw in range(16):
        ledger.start(f"comparison/{draw}")
        left, right = (
            _read_draw(directory, "primary", draw),
            _read_draw(directory, "parity", draw),
        )
        if left.keys() != right.keys() or any(
            array_reference(left[n]) != array_reference(right[n]) for n in left
        ):
            msg = f"Projection batching/order changed exact draw{draw} bytes"
            raise RuntimeError(msg)
        write_record(
            directory / f"exact-comparison-{draw:02d}.json",
            {
                "draw_id": draw,
                "exact": True,
                "arrays": {
                    name: array_reference(value) for name, value in left.items()
                },
            },
        )
        del left, right
        ledger.finish(f"comparison/{draw}")


def run_row(  # noqa: C901, PLR0913, PLR0915, PLR0917 -- one finite row with separate failure phases
    identity: int,
    output: Path,
    model_directory: Path,
    observed_path: Path,
    design_path: Path,
    expected_design_sha: str,
) -> dict[str, Any]:
    """Run one fixed row after external frozen-source/resource/model approval."""
    output.mkdir(mode=0o700)
    ledger = PhaseLedger(output, identity)
    calls = {"four_unit_forward": 0, "conditioning": 0}
    try:
        resources = _resources()
        original, fit, observed, observed_features = _load_inputs(
            model_directory, observed_path
        )
        if file_digest(design_path) != expected_design_sha:
            msg = "Shared immutable projection design checksum differs"
            raise ValueError(msg)
        prototype = make_problem(observed, kappa=0.75)
        with np.load(design_path, allow_pickle=False) as arrays:
            expected = {
                f"{name}_{field}": getattr(prototype.cohort, field)[name]
                for name in CHANNELS
                for field in ("times", "masks")
            }
            if set(arrays.files) != set(expected) or any(
                array_reference(arrays[n]) != array_reference(v)
                for n, v in expected.items()
            ):
                msg = (
                    "Shared projection design differs from qualified fixed times/masks"
                )
                raise ValueError(msg)
        design = {"sha256": expected_design_sha, "path": str(design_path)}
        guard_directory = output / "proposal-guard"
        guard_directory.mkdir()
        guard = ProposalGuard(guard_directory)
        forward = jax.jit(prototype.evaluate)
        write_record(
            output / "execution.json",
            {
                "row": identity,
                "resources": resources,
                "plan": HELDOUT,
                "source": source_reference().model_dump(mode="json"),
                "shared_design": design,
                "original_training_provenance": original.model_dump(mode="json"),
            },
        )
        write_record(output / "address-disjointness.json", disjoint_addresses(identity))
        ledger.start("generation")
        parameters, simulation = (
            addressed("parameters", identity),
            addressed("simulation", identity),
        )
        truth = PRIOR.sample(parameters)
        theta = np.asarray(
            [truth[n].item() for n in PRIOR.parameter_names], dtype=np.float64
        )
        save_numeric(output / "truth.npz", {"theta": theta})
        write_record(
            output / "truth-keys.json",
            {
                "parameters": parameters.model_dump(mode="json"),
                "simulation": simulation.model_dump(mode="json"),
            },
        )
        calls["four_unit_forward"] += 1
        cohort, raw = _generate(
            prototype,
            forward,
            theta,
            simulation,
            guard,
            output / "failed-generation-forward.npz",
        )
        save_cohort(output / "cohort.npz", cohort, raw, simulation)
        readback = load_cohort(
            output / "cohort.npz", file_digest(output / "cohort.npz")
        )
        if readback.reference != cohort.reference:
            msg = "Fresh cohort changed during lossless readback"
            raise RuntimeError(msg)
        features = cohort.features(
            columns=dict.fromkeys(CHANNELS, ("status", "lower_limit"))
        )
        require_carrier(features, features)
        save_numeric(
            output / "features.npz",
            {"float64": features, "float32": features.astype(np.float32)},
        )
        del raw, readback
        ledger.finish("generation")
        fresh_problem = make_problem(cohort, kappa=0.75)
        sampling_key = addressed("conditional", identity)
        # The manifest needs the complete fresh provenance before callbacks execute.
        # Native sampling metadata is computed identically from the immutable model
        # and exact condition bytes; the actual returned provenance is checked below.
        captured: dict[str, Any] = {}
        mapped = {
            "parameters": {
                "runner": runner_key("parameters", identity).model_dump(mode="json"),
                "actual": parameters.model_dump(mode="json"),
            },
            "simulation": {
                "runner": runner_key("simulation", identity).model_dump(mode="json"),
                "actual": simulation.model_dump(mode="json"),
            },
            "conditioning": {
                "runner": runner_key("estimator.reporting", identity).model_dump(
                    mode="json"
                ),
                "actual": sampling_key.model_dump(mode="json"),
            },
            "ranks": {
                name: runner_key(f"calibration.rank.{name}", identity).model_dump(
                    mode="json"
                )
                for name in POPULATION_NAMES
            },
        }
        write_record(output / "stream-mapping.json", mapped)
        # A prospective derived provenance binds original training identity; actual
        # native reporting provenance is retained separately after conditioning.
        expected_native = _native_reporting_provenance(fit, features, sampling_key)
        provenance = fresh_provenance(
            fresh_problem,
            original,
            expected_native,
            features,
            sampling_key,
            ArtifactReference.from_bytes(
                (model_directory / "model.pt").read_bytes(),
                kind="sbi-model-artifact-v1",
            ),
        )

        def condition(carrier: Any, key: RandomKey) -> SBCFit:
            require_key(key, runner_key("estimator.reporting", identity))
            require_carrier(carrier, features)
            ledger.start("conditioning")
            if calls["conditioning"]:
                msg = "One held-out row permits exactly one conditioning call"
                raise RuntimeError(msg)
            calls["conditioning"] += 1
            posterior = _condition_observed(
                fit, features.astype(np.float32), sampling_key, output
            )
            host = _host_posterior(
                posterior, lambda value: value.detach().cpu().numpy()
            )
            host.provenance.require_match(expected_native)
            population32 = np.stack([v.values[0] for v in host.draws], axis=-1)
            captured["population"] = promote_population(population32)
            derived = Posterior(
                host.draws,
                host.coordinates,
                provenance,
                sample_axis=host.sample_axis,
                sample_stats=host.sample_stats,
            )
            _snapshot(derived, output / "posterior.nc")
            write_record(
                output / "native-reporting-sidecar.json",
                {
                    "provenance": host.provenance.model_dump(mode="json"),
                    "numeric_payload": {
                        "path": "posterior.nc",
                        "sha256": file_digest(output / "posterior.nc"),
                    },
                    "derivation": provenance.model_dump(mode="json"),
                    "note": (
                        "native historical target retained; "
                        "derived fresh target shares exact draws, no retraining"
                    ),
                },
            )
            restored = load_netcdf(output / "posterior.nc", expected=provenance)
            draws = {v.name: v.values[0] for v in restored.draws}
            write_record(
                output / "rank-arithmetic-inputs.json",
                {
                    name: {
                        **rank_inputs(draws[name], float(np.asarray(truth[name]))),
                        "prior_sd": sd,
                    }
                    for name, sd in zip(POPULATION_NAMES, (0.2, 0.2, 1.0), strict=True)
                },
            )
            save_numeric(
                output / "population-pushforwards.npz",
                {
                    "sigma": np.exp(captured["population"][:, 1]),
                    "tau": -0.4
                    + 0.3
                    * importlib.import_module("scipy.special").expit(
                        captured["population"][:, 2]
                    ),
                },
            )
            ledger.finish("conditioning")
            return SBCFit(
                draws,
                {
                    "adequacy": HELDOUT["adequacy"],
                    "original_warning": HELDOUT["training_status"],
                    "mapped_streams": mapped,
                },
                kind="independent",
                adequate=None,
                effective_sample_size=None,
            )

        def estimator(carrier: Any, key: RandomKey) -> SBCFit:
            try:
                return condition(carrier, key)
            except BaseException as error:
                original_trace = traceback.format_exc()
                secondary = None
                try:
                    synchronize(tuple(captured.values()))
                except BaseException as drain_error:  # noqa: BLE001
                    secondary = (
                        f"{type(drain_error).__name__}: {traceback.format_exc()}"
                    )
                write_record(
                    output / "conditioning-failed.json",
                    {
                        "error": type(error).__name__,
                        "reason": str(error),
                        "traceback": original_trace,
                        "secondary_drain_error": secondary,
                        "calls": dict(calls),
                        "key": sampling_key.model_dump(mode="json"),
                        "retry": False,
                    },
                )
                raise

        ledger.start("rank")
        execution = prepared_sbc(
            identity,
            truth,
            features,
            observed_features,
            estimator,
            provenance,
            output / "sbc",
        )
        write_record(
            output / "sbc-execution.json",
            {
                **asdict(execution),
                "written_semantics": "includes newly written failures",
            },
        )
        if execution.failed or execution.written != 1 or execution.resumed:
            msg = "Held-out rank attempt failed or reused an unexpected prior record"
            raise RuntimeError(msg)
        ledger.finish("rank")
        _project(
            identity,
            output,
            captured["population"],
            prototype,
            forward,
            guard,
            ledger,
            design,
            calls,
        )
        synchronize(None)
        result = {
            "row": identity,
            "calls": calls,
            "sbc": asdict(execution),
            "adequacy": HELDOUT["adequacy"],
            "new_unit_semantics": HELDOUT["new_unit_ids"],
        }
        write_record(output / "result.json", result)
    except BaseException as error:
        original_trace = traceback.format_exc()
        secondary = None
        try:
            synchronize(None)
        except BaseException as drain_error:  # noqa: BLE001 -- retain secondary drain
            secondary = f"{type(drain_error).__name__}: {traceback.format_exc()}"
        ledger.close_failure(f"{type(error).__name__}: {error}")
        write_record(
            output / "failed.json",
            {
                "row": identity,
                "error": type(error).__name__,
                "reason": str(error),
                "traceback": original_trace,
                "secondary_drain_error": secondary,
                "calls": calls,
                "retry": False,
                "adequacy": HELDOUT["adequacy"],
            },
        )
        raise
    return result


def main() -> None:
    """Require one row, immutable artifacts and external resource ownership."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", type=int, choices=range(8))
    parser.add_argument("output", type=Path)
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("observed", type=Path)
    parser.add_argument("shared_design", type=Path)
    parser.add_argument("expected_design_sha256")
    args = parser.parse_args()
    with x64_context():
        print(
            json.dumps(
                run_row(
                    args.row,
                    args.output,
                    args.model_directory,
                    args.observed,
                    args.shared_design,
                    args.expected_design_sha256,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
