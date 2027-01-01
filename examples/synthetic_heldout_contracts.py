"""Pure finite-address, numeric-carrier and phase contracts for held-out wiring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from op_infer.posterior import Provenance

# Heterogeneous phase metadata never stores numeric posterior arrays.
# ruff: noqa: ANN401

PLAN_PATH = Path(__file__).with_name("synthetic_heldout_plan.json")
PLAN = json.loads(PLAN_PATH.read_text())


def addressed(name: str, identity: int, draw: int | None = None) -> RandomKey:
    """Map row/draw identity to one prospective key, independent of traversal."""
    if type(identity) is not int or identity not in PLAN["ids"]:
        msg = "Held-out row must be an integer ID0..7"
        raise ValueError(msg)
    if name in {"new_unit_effects", "new_unit_observation"}:
        if type(draw) is not int or draw not in PLAN["selected_draw_ids"]:
            msg = "Projection requires an exact selected draw ID0..15"
            raise ValueError(msg)
        index = 16 * identity + int(draw)
    else:
        if draw is not None or name not in {"parameters", "simulation", "conditional"}:
            msg = "Unknown held-out key role or unexpected draw index"
            raise ValueError(msg)
        index = identity
    return RandomKey(**PLAN[name], index=index)


def runner_key(role: str, identity: int) -> RandomKey:
    """Preserve the existing SBC runner addresses separately from mapped keys."""
    return RandomKey(seed=867152, stream=role, index=identity)


def require_key(actual: RandomKey, expected: RandomKey) -> None:
    """Reject an unexpected callback address rather than silently remapping it."""
    if actual != expected:
        msg = "SBC callback received an unexpected named stream/address"
        raise ValueError(msg)


def array_reference(values: NDArray[Any]) -> dict[str, Any]:
    """Identify exact numeric dtype, shape and bytes, without embedding arrays."""
    return {
        "dtype": values.dtype.str,
        "shape": list(values.shape),
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def require_carrier(actual: object, expected: NDArray[np.float64]) -> None:
    """Check captured finite float64 carrier before any float32 conditioning."""
    value = np.asarray(actual)
    if (
        expected.dtype != np.dtype(np.float64)
        or not np.isfinite(expected).all()
        or array_reference(value) != array_reference(expected)
    ):
        msg = "Fresh SBC carrier differs in exact dtype/shape/numeric bytes"
        raise ValueError(msg)


def batches(mode: str) -> tuple[tuple[int, ...], ...]:
    """Group fixed draw IDs on the host; no outer vectorization or RNG state."""
    row = PLAN[mode]
    return tuple(
        tuple(row["draw_ids"][start : start + row["batch_size"]])
        for start in range(0, 16, row["batch_size"])
    )


def promote_population(values: NDArray[np.float32]) -> NDArray[np.float64]:
    """Promote exact native float32 values; recover no lost precision."""
    if values.dtype != np.dtype(np.float32) or values.shape != (256, 3):
        msg = "Require exactly256 native float32 population draws and three sites"
        raise ValueError(msg)
    if not np.isfinite(values).all():
        msg = "Nonfinite native draws close the row without filtering/replacement"
        raise ValueError(msg)
    return values.astype(np.float64)


def rank_inputs(values: NDArray[Any], truth: float) -> dict[str, Any]:
    """Match the existing PIT's float64 comparison rather than scalar promotion."""
    promoted = np.asarray(values, dtype=np.float64)
    return {
        "strict_less": int(np.count_nonzero(promoted < truth)),
        "equal": int(np.count_nonzero(promoted == truth)),
        "draws": promoted.size,
        "tie_rule": "existing continuous deterministic midrank",
        "comparison_dtype": "float64",
        "posterior_sd_ddof": 1,
    }


def disjoint_addresses(identity: int) -> dict[str, Any]:
    """Verify named-address separation without claiming proof of RNG independence."""
    old = {
        RandomKey(seed=867149, stream=stream, index=index).model_dump_json()
        for stream in (
            "synthetic-smoke.bank/parameters",
            "synthetic-smoke.bank/simulation",
            "synthetic-smoke.bank/simulation/log_x",
            "synthetic-smoke.bank/simulation/z",
        )
        for index in range(512)
    }
    for seed, stream in (
        (867147, "synthetic-smoke.observed"),
        (867147, "synthetic-smoke.observed/log_x"),
        (867147, "synthetic-smoke.observed/z"),
        (867150, "synthetic-smoke.npe"),
        (867151, "synthetic-smoke.conditional"),
    ):
        old.add(RandomKey(seed=seed, stream=stream).model_dump_json())
    actual = [
        addressed(role, identity)
        for role in ("parameters", "simulation", "conditional")
    ]
    actual.extend(
        addressed(role, identity, draw)
        for draw in range(16)
        for role in ("new_unit_effects", "new_unit_observation")
    )
    noise = [
        addressed("simulation", identity),
        *(addressed("new_unit_observation", identity, draw) for draw in range(16)),
    ]
    actual.extend(
        key.model_copy(update={"stream": key.stream + "/" + channel})
        for key in noise
        for channel in ("log_x", "z")
    )
    if any(key.model_dump_json() in old for key in actual):
        msg = (
            "Held-out address aliases an original "
            "observed/bank/training/conditional key"
        )
        raise ValueError(msg)
    return {
        "row": identity,
        "old_address_count": len(old),
        "old_address_set_sha256": hashlib.sha256(
            json.dumps(sorted(old)).encode()
        ).hexdigest(),
        "bank_seed": 867149,
        "address_scope": (
            "root and channel addresses; prior scalar substreams derive unchanged "
            "/prior/<name>; all old/new roots have distinct seeds"
        ),
        "bank_ids_including_validation": [0, 511],
        "actual_new_keys": [key.model_dump(mode="json") for key in actual],
        "address_intersection": 0,
        "interpretation": (
            "named addresses differ; content equality is not RNG reuse evidence"
        ),
    }


def prepared_sbc(  # noqa: PLR0913, PLR0917 -- complete fixed callback contract
    identity: int,
    truth: dict[str, Any],
    features: NDArray[np.float64],
    observed: NDArray[np.float64],
    condition: Callable[[Any, RandomKey], Any],
    provenance: Provenance,
    directory: Path,
) -> Any:
    """Run existing SBC once with captured truth/data, never regenerate callbacks."""
    from op_infer.sbc import SBCEstimand, run_sbc  # noqa: PLC0415 -- study operation

    def prior_callback(key: RandomKey) -> Any:
        require_key(key, runner_key("parameters", identity))
        return truth

    def simulation_callback(received: Any, key: RandomKey) -> Any:
        require_key(key, runner_key("simulation", identity))
        if set(received) != set(truth) or any(
            array_reference(np.asarray(received[n]))
            != array_reference(np.asarray(truth[n]))
            for n in truth
        ):
            msg = "Runner changed the captured full-prior truth"
            raise ValueError(msg)
        return features

    def estimator(carrier: Any, key: RandomKey) -> Any:
        require_key(key, runner_key("estimator.reporting", identity))
        require_carrier(carrier, features)
        return condition(carrier, key)

    def transform(name: str) -> Callable[[Mapping[str, Any]], Any]:
        def value(parameters: Mapping[str, Any]) -> Any:
            return parameters[name]

        return value

    return run_sbc(
        prior_callback,
        simulation_callback,
        estimator,
        estimands={
            name: SBCEstimand(transform(name), prior_sd=sd, atoms=False)
            for name, sd in zip(PLAN["population_names"], PLAN["prior_sd"], strict=True)
        },
        observed=observed,
        mask=np.ones_like(observed, dtype=bool),
        directory=directory,
        replicate_ids=(identity,),
        seed=867152,
        provenance=provenance,
        n_jobs=1,
    )


class PhaseLedger:
    """Prospective fixed denominators and immutable bounded metadata snapshots."""

    def __init__(self, directory: Path, identity: int) -> None:
        """Declare every generation/conditioning/rank/projection/comparison phase."""
        addressed("parameters", identity)
        self.directory = directory
        self.identity = identity
        self.entries = {
            name: {"status": "not_run", "reason": "fixed dependent phase pending"}
            for name in (
                "generation",
                "conditioning",
                "rank",
                *(
                    f"{kind}/{draw}"
                    for kind in ("primary", "parity", "comparison")
                    for draw in range(16)
                ),
            )
        }
        self.entries["adequacy"] = {"status": "unassessed", "reason": PLAN["adequacy"]}
        self.sequence = 0
        self.publish()

    def publish(self) -> None:
        """Retain every phase transition without replacing an earlier receipt."""
        path = self.directory / f"phase-{self.sequence:03d}.json"
        with path.open("x") as stream:
            json.dump({"row": self.identity, "entries": self.entries}, stream, indent=2)
            stream.write("\n")
        self.sequence += 1

    def start(self, name: str) -> None:
        """Consume one phase once; no resumed or retrying execution is admitted."""
        if self.entries[name]["status"] != "not_run":
            msg = "A fixed held-out phase may start only once"
            raise RuntimeError(msg)
        self.entries[name] = {"status": "started", "reason": "explicit fixed attempt"}
        self.publish()

    def finish(self, name: str, *, error: str | None = None) -> None:
        """Preserve failure separately from previously completed rank evidence."""
        if self.entries[name]["status"] != "started":
            msg = "Only an active held-out phase can finish"
            raise RuntimeError(msg)
        self.entries[name] = {
            "status": "completed" if error is None else "failed",
            "reason": "fixed attempt completed" if error is None else error,
        }
        self.publish()

    def close_failure(self, reason: str) -> None:
        """Account for every active/unrun dependent without fabricating success."""
        for name, record in self.entries.items():
            if record["status"] == "started":
                self.entries[name] = {"status": "failed", "reason": reason}
            elif record["status"] == "not_run":
                self.entries[name] = {"status": "not_run", "reason": reason}
        self.publish()
