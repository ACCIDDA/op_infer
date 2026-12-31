"""Explicit discrete generation and numeric artifacts for synthetic smoke #147.

The generator reads design times and masks, then generates fresh noisy reports
and censor statuses. Existing observed values/statuses never enter generation.
It runs no datasets or banks on import and never replaces an invalid draw.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from synthetic_ode import CHANNELS, PLAN, PRIOR, UNITS, SyntheticProblem
from synthetic_ode_smoke import ProposalGuard, synchronize

from op_infer.cohort import ChannelLayout, CohortLayout, UnitCohort
from op_infer.observe import CensoredNormalObservation
from op_infer.posterior import ArtifactReference

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from op_infer.rng import RandomKey

SMOKE_PLAN_PATH = Path(__file__).with_name("synthetic_smoke_plan.json")
SMOKE_PLAN = json.loads(SMOKE_PLAN_PATH.read_text())
POPULATION_NAMES = ("rate_location", "rate_log_scale", "origin_latent")
SOURCE_NAMES = (
    "synthetic_ode.py",
    "synthetic_ode_reference.py",
    "synthetic_ode_plan.json",
    "qualify_synthetic_ode.py",
    "synthetic_ode_smoke.py",
    "synthetic_smoke_reference.py",
    "synthetic_smoke_data.py",
    "synthetic_smoke_plan.json",
    "qualify_synthetic_smoke.py",
    "run_synthetic_smoke.py",
)


def write_record(path: Path, value: object) -> None:
    """Create one small finite metadata record without overwriting evidence."""
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def file_digest(path: Path) -> str:
    """Identify an input file by its complete bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_reference() -> ArtifactReference:
    """Bind the complete fixed composition, plans, references and CLI sources."""
    manifest = {
        name: file_digest(Path(__file__).with_name(name)) for name in SOURCE_NAMES
    }
    return ArtifactReference.from_bytes(
        json.dumps(manifest, sort_keys=True).encode(), kind="synthetic-smoke-source-v1"
    )


def generate_cohort(
    problem: SyntheticProblem,
    forward: Callable[[Any], tuple[Any, Any]],
    theta: NDArray[np.float64],
    key: RandomKey,
    guard: ProposalGuard,
) -> tuple[UnitCohort, dict[str, NDArray[Any]]]:
    """Generate once from checked discrete means and independently keyed reports.

    Returned raw numeric evidence includes the exact input, states and each
    uncensored reading. Only design times/masks and the declared reporting law
    are borrowed from the prototype. Failure closes this attempt, without retry.
    """
    values, flags = forward(jnp.asarray(theta, dtype=jnp.float64))
    synchronize((values, flags))
    values_host, flags_host = np.asarray(values), np.asarray(flags)
    prior = PRIOR.log_prob(dict(zip(PRIOR.parameter_names, theta, strict=True)))
    codes = np.concatenate(
        (flags_host.reshape(-1), np.isfinite(theta), np.atleast_1d(np.isfinite(prior)))
    )
    guard.check(jnp.asarray(np.all(codes)), jnp.asarray(codes))
    synchronize(None)
    prototype = problem.cohort
    reports, cells = {}, {}
    raw: dict[str, NDArray[Any]] = {
        "theta": theta.copy(),
        "forward_values": values_host,
        "forward_flags": flags_host,
    }
    for channel, component in (("log_x", 2), ("z", 1)):
        mean = np.asarray(
            prototype.time_grid().select(channel, values_host[..., component])
        )
        law = CensoredNormalObservation(scale=PLAN["observations"][channel]["scale"])
        channel_key = key.model_copy(update={"stream": f"{key.stream}/{channel}"})
        readings = np.asarray(law.sample(mean, channel_key), dtype=np.float64)
        limit = np.full_like(readings, PLAN["observations"][channel]["lower_limit"])
        upper = np.full_like(readings, np.inf)
        reported, status = law.censor(readings, lower_limit=limit, upper_limit=upper)
        finite = np.isfinite(readings) & np.isfinite(reported)
        guard.check(jnp.asarray(np.all(finite)), jnp.asarray(finite.reshape(-1)))
        synchronize(None)
        selected = prototype.masks[channel]
        reports[channel] = np.where(selected, reported, 0.0)
        cells[channel] = {
            "status": np.where(selected, status, np.int32(0)),
            "lower_limit": np.where(selected, limit, 0.0),
            "upper_limit": np.where(selected, upper, 0.0),
        }
        raw[f"{channel}_mean"] = mean
        raw[f"{channel}_raw"] = readings
    return (
        UnitCohort(prototype.layout, prototype.times, reports, prototype.masks, cells),
        raw,
    )


def save_numeric(path: Path, arrays: dict[str, NDArray[Any]]) -> None:
    """Create a lossless numeric NPZ with no object payload or silent overwrite."""
    if any(array.dtype.kind not in "biuf" for array in arrays.values()):
        msg = "Synthetic numeric artifacts refuse non-numeric/object arrays"
        raise TypeError(msg)
    # The fixed keys never include NumPy2.6's newly reserved allow_pickle keyword.
    native_save: Any = np.savez_compressed
    with path.open("xb") as output:
        native_save(output, **arrays)


def save_bank_row(
    path: Path,
    cohort: UnitCohort,
    raw: dict[str, NDArray[Any]],
    key: RandomKey,
    design_sha256: str,
) -> None:
    """Retain generated values once and reference the bank's shared design payload."""
    arrays = dict(raw)
    for channel in CHANNELS:
        arrays[f"{channel}_values"] = cohort.values[channel]
        arrays[f"{channel}_status"] = cohort.cell_data[channel]["status"]
    save_numeric(path, arrays)
    write_record(
        path.with_suffix(".json"),
        {
            "design_sha256": design_sha256,
            "cohort": cohort.reference.model_dump(mode="json"),
            "npz_sha256": file_digest(path),
            "generation_key": key.model_dump(mode="json"),
        },
    )


def save_cohort(
    path: Path, cohort: UnitCohort, raw: dict[str, NDArray[Any]], key: RandomKey
) -> None:
    """Save lossless NPZ values and a separate small layout/content receipt."""
    arrays = dict(raw)
    for channel in CHANNELS:
        for field in ("times", "values", "masks"):
            arrays[f"{channel}_{field}"] = getattr(cohort, field)[channel]
        for name, value in cohort.cell_data[channel].items():
            arrays[f"{channel}_cell_{name}"] = value
    save_numeric(path, arrays)
    write_record(
        path.with_suffix(".json"),
        {
            "layout": cohort.layout.model_dump(mode="json"),
            "cohort": cohort.reference.model_dump(mode="json"),
            "npz_sha256": file_digest(path),
            "source": source_reference().model_dump(mode="json"),
            "generation_key": key.model_dump(mode="json"),
        },
    )


def load_cohort(path: Path, expected_sha256: str) -> UnitCohort:
    """Read the exact independently supplied observed dataset identity."""
    if file_digest(path) != expected_sha256:
        msg = "Observed dataset differs from the independently supplied checksum"
        raise ValueError(msg)
    metadata = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as arrays:
        cohort = UnitCohort(
            CohortLayout(
                units=UNITS,
                channels=tuple(ChannelLayout(name=name, size=5) for name in CHANNELS),
            ),
            {channel: arrays[f"{channel}_times"] for channel in CHANNELS},
            {channel: arrays[f"{channel}_values"] for channel in CHANNELS},
            {channel: arrays[f"{channel}_masks"] for channel in CHANNELS},
            {
                channel: {
                    field: arrays[f"{channel}_cell_{field}"]
                    for field in ("status", "lower_limit", "upper_limit")
                }
                for channel in CHANNELS
            },
        )
    if metadata[
        "npz_sha256"
    ] != expected_sha256 or cohort.reference != ArtifactReference.model_validate(
        metadata["cohort"]
    ):
        msg = "Observed layout/content receipt differs"
        raise ValueError(msg)
    return cohort
