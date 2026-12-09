"""Qualify compiled Gaussian decay, then run a deliberately small native SBC bank.

Run ``python examples/compiled_inference.py NEW_DIRECTORY`` with op/numpyro/study
extras. The physical rate is fixed in the amplitude fit; likelihood refinement
also differentiates the rate. This is a synthetic CPU float64 control.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from compiled_forward import forward_provenance

from op_infer.adapters.numpyro import (
    NutsSettings,
    SiteLayout,
    fit_nuts,
    numpyro_backend_versions,
)
from op_infer.adapters.op import FixedForwardSettings, compiled_forward
from op_infer.calibrate import aggregate, gate, load_replicates
from op_infer.forward import CallableForward, ForwardDesign
from op_infer.observe import IIDObservation
from op_infer.posterior import ArtifactReference, DerivativeContract, Provenance
from op_infer.priors import JointPrior, Normal, PriorParameter
from op_infer.rng import RandomKey
from op_infer.sbc import SBCEstimand, SBCFit, run_sbc

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

TIMES = (0.0, 0.25, 0.5, 1.0, 2.0)
RATE = 0.7
SENSOR = IIDObservation(family="normal", scale=0.2)
PRIOR = JointPrior(
    parameters=(PriorParameter(name="amplitude", distribution=Normal()),)
)
DATA = np.asarray([0.9, 0.7, 0.65, 0.4, 0.3])


def reference(value: object, kind: str) -> ArtifactReference:
    """Reference portable controls and outputs without a second metadata schema."""
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True, allow_nan=False).encode(), kind=kind
    )


def problem(
    max_step: float, config: NutsSettings, data: np.ndarray[Any, Any]
) -> tuple[CallableForward, Provenance]:
    """Bind the physical prior, observation law, numerical mesh and native fit."""
    compiler = importlib.import_module("op_system")
    compiled = compiler.compile_spec(
        {
            "kind": "expr",
            "state": ["x"],
            "equations": {"x": "-rate*x"},
            "observables": {"value": {"expr": "x"}},
        }
    )
    settings = FixedForwardSettings(times=TIMES, max_step=max_step, fixed_loop="scan")
    base = forward_provenance(compiled, settings)
    assert base.numerical is not None  # noqa: S101 -- constructed above
    numerical = base.numerical.model_copy(
        update={
            "field_prior": PRIOR.reference,
            "derivative": DerivativeContract(
                mode="discrete_autodiff",
                parameters=("amplitude", "rate"),
                adaptive_path="not_applicable",
                graph_scope=reference(
                    "JAX CPU float64 fixed scan; first derivatives", "graph-v1"
                ),
                qualification=base.numerical.qualification,
            ),
        }
    )
    numerical = numerical.model_copy(
        update={
            "errors": tuple(
                component.model_copy(
                    update={
                        "status": "specified",
                        "controls": config.reference,
                        "reason": (
                            "Finite native NUTS Monte Carlo; no achieved error bound"
                        ),
                        "evidence": None,
                    }
                )
                if component.kind in {"sampler", "monte_carlo"}
                else component
                for component in numerical.errors
            )
        }
    )
    intended = reference(
        {
            "prior": PRIOR.reference.digest,
            "sensor": SENSOR.reference.digest,
            "times": TIMES,
            "rate_in_fit": RATE,
            "data": data.tolist(),
        },
        "analytic-decay-statistical-target-v1",
    )
    source_files = [Path(__file__), Path(__file__).with_name("compiled_forward.py")]
    for name in (
        "op_infer.adapters.op",
        "op_infer.adapters.numpyro",
        "op_infer.observe",
        "op_infer.priors",
        "op_infer.sbc",
        "op_infer.posterior",
        "op_infer.rng",
    ):
        location = importlib.import_module(name).__file__
        if location is None:
            msg = f"Missing source for {name}"
            raise RuntimeError(msg)
        source_files.append(Path(location))
    source = reference(
        {
            str(p.name): ArtifactReference.from_bytes(
                p.read_bytes(), kind="source-v1"
            ).digest
            for p in source_files
        },
        "compiled-inference-source-v1",
    )
    provenance = Provenance.model_validate(
        {
            **base.model_dump(),
            "prior": PRIOR.reference,
            "design": reference(
                {"times": TIMES, "data": data.tolist()}, "observed-design-v1"
            ),
            "target": base.target.model_copy(
                update={
                    "intended": intended,
                    "evaluated": reference(
                        {"target": intended.digest, "solver": numerical.solver.digest},
                        "discrete-target-v1",
                    ),
                }
            ),
            "numerical": numerical,
            "estimator_stage": "compiled-decay-native-fit",
            "estimator_settings": config.reference,
            "backend_versions": tuple(
                sorted(
                    numpyro_backend_versions()
                    + tuple(
                        item
                        for item in base.backend_versions
                        if item.name not in {v.name for v in numpyro_backend_versions()}
                    ),
                    key=lambda item: item.name,
                )
            ),
            "commit": source,
        }
    )

    def initial(theta: Mapping[str, object], _design: object) -> object:
        return jnp.reshape(cast("Any", theta["amplitude"]), (1,))

    return compiled_forward(
        compiled,
        settings=settings,
        initial_state=initial,
        parameter_names=("amplitude", "rate"),
        output_names=("value",),
        provenance=provenance,
    ), provenance


def settings(key: RandomKey) -> NutsSettings:
    """Keep addressed sampling controls separate from numerical accuracy."""
    return NutsSettings(
        key=key,
        sites=(SiteLayout(name="amplitude"),),
        num_warmup=128,
        num_samples=256,
        num_chains=2,
        enable_x64=True,
        target_accept_prob=0.9,
    )


def refinement() -> list[dict[str, object]]:
    """Compare actual observation likelihood/gradient to independent analytic math."""
    rows = []
    for rate in (0.15, RATE, 2.0):
        print(f"Refining likelihood at rate={rate}", file=sys.stderr, flush=True)  # noqa: T201
        previous = None
        for step in (0.25, 0.125, 0.0625):
            forward, provenance = problem(
                step, settings(RandomKey(seed=2026, stream="control")), DATA
            )
            design = ForwardDesign(provenance.design, None)

            def likelihood(
                theta: Any,  # noqa: ANN401 -- native AD boundary
                forward: CallableForward = forward,
                design: ForwardDesign = design,
            ) -> Any:  # noqa: ANN401 -- native AD boundary
                values = forward(
                    {"amplitude": theta[0], "rate": theta[1]},
                    design,
                    RandomKey(seed=2026, stream="deterministic"),
                )["value"]
                return jnp.sum(SENSOR.log_prob(values, jnp.asarray(DATA)))

            theta = jnp.asarray([1.1, rate])
            value, gradient = jax.jit(jax.value_and_grad(likelihood))(theta)
            basis = np.exp(-rate * np.asarray(TIMES))
            mean = 1.1 * basis
            residual = DATA - mean
            exact = np.sum(
                -0.5 * (residual / SENSOR.scale) ** 2
                - np.log(SENSOR.scale * np.sqrt(2 * np.pi))
            )
            exact_gradient = np.asarray(
                [
                    np.sum(residual * basis / SENSOR.scale**2),
                    np.sum(residual * (-np.asarray(TIMES) * mean) / SENSOR.scale**2),
                ]
            )
            errors = np.asarray(
                [
                    abs(float(value) - exact),
                    np.max(np.abs(np.asarray(gradient) - exact_gradient)),
                ]
            )
            if previous is not None and not np.all(errors <= previous + 1e-11):
                msg = "Likelihood or first-gradient error increased on refinement"
                raise RuntimeError(msg)
            if step == 0.0625 and np.max(errors) > 5e-4:
                msg = "Refined likelihood/gradient missed fixture tolerance"
                raise RuntimeError(msg)
            rows.append(
                {
                    "rate": rate,
                    "max_step": step,
                    "log_likelihood_error": float(errors[0]),
                    "max_gradient_error": float(errors[1]),
                    "provenance": provenance.model_dump(mode="json"),
                }
            )
            previous = errors
    return rows


def run_example(directory: Path) -> dict[str, object]:
    """Retain native-fit calibration attempts, failures and analytic moment controls."""
    if directory.exists():
        msg = "Use a new output directory; preserve earlier qualification receipts"
        raise ValueError(msg)
    directory.mkdir(parents=True)
    rows = refinement()
    (directory / "refinement.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )
    config = settings(RandomKey(seed=2026, stream="fit_recipe"))
    forward, provenance = problem(0.0625, config, DATA)
    design = ForwardDesign(provenance.design, None)

    def model(data: Any) -> None:  # noqa: ANN401 -- native NumPyro input
        amplitude = numpyro.sample("amplitude", Normal().numpyro())
        latent = forward(
            {"amplitude": amplitude, "rate": jnp.asarray(RATE)},
            design,
            RandomKey(seed=2026, stream="deterministic"),
        )["value"]
        numpyro.factor("measurement", jnp.sum(SENSOR.log_prob(latent, data)))

    def prior(key: RandomKey) -> Mapping[str, ArrayLike]:
        return PRIOR.sample(key)

    def simulate(theta: Mapping[str, ArrayLike], key: RandomKey) -> ArrayLike:
        # The intended continuous model generates data; fitting uses the discrete solve.
        mean = float(np.asarray(theta["amplitude"])) * np.exp(-RATE * np.asarray(TIMES))
        return np.asarray(SENSOR.sample(mean, key))

    def fit(data: ArrayLike, key: RandomKey) -> SBCFit:
        print(f"Native fit {key.stream}/{key.index}", file=sys.stderr, flush=True)  # noqa: T201
        current = settings(key)
        native_directory = directory / "native"
        native_directory.mkdir(exist_ok=True)
        prefix = native_directory / f"attempt-{key.index:020d}"
        prefix.with_suffix(".plan.json").write_text(
            json.dumps(
                {
                    "key": key.model_dump(mode="json"),
                    "settings": json.loads(current.manifest_json()),
                    "data": np.asarray(data).tolist(),
                },
                indent=2,
                allow_nan=False,
            )
        )
        # Data and random-address settings belong to this fit, not another replicate.
        _, identity = problem(0.0625, current, np.asarray(data))
        result = fit_nuts(
            model,
            settings=current,
            provenance=identity,
            model_args=(jnp.asarray(data),),
        )
        draws = np.asarray(result.posterior.draws[0].values).ravel()
        raw = result.diagnostics[0]
        raw_ess = float(raw.ess)
        raw_rhat = None if raw.split_r_hat is None else float(raw.split_r_hat)
        # Retain arrays before any numerical or SBC admission check can refuse.
        np.savez(
            prefix.with_suffix(".npz"),
            draws=np.asarray(result.posterior.draws[0].values),
            ess=raw.ess,
            classic_split_r_hat=np.asarray(np.nan if raw_rhat is None else raw_rhat),
        )
        basis = np.exp(-RATE * np.asarray(TIMES))
        variance = 1 / (1 + np.sum(basis**2) / SENSOR.scale**2)
        mean = variance * np.sum(basis * np.asarray(data)) / SENSOR.scale**2
        discrete_basis = np.asarray(
            forward(
                {"amplitude": jnp.asarray(1.0), "rate": jnp.asarray(RATE)},
                design,
                RandomKey(seed=2026, stream="deterministic"),
            )["value"]
        )
        discrete_variance = 1 / (1 + np.sum(discrete_basis**2) / SENSOR.scale**2)
        discrete_mean = (
            discrete_variance
            * np.sum(discrete_basis * np.asarray(data))
            / SENSOR.scale**2
        )
        moments_passed = bool(
            max(abs(discrete_mean - mean), abs(discrete_variance - variance)) <= 1e-7
        )
        # This cap is bookkeeping, not a claim that remaining draws are independent.
        effective_ess = min(raw_ess, 128.0)
        admissible = bool(
            moments_passed
            and np.isfinite(raw_ess)
            and raw_ess >= 100
            and raw_rhat is not None
            and np.isfinite(raw_rhat)
            and raw_rhat <= 1.05
            and sum(result.divergences_per_chain) == 0
            and result.nonfinite_values == 0
            and abs(draws.mean() - discrete_mean)
            <= 6 * np.sqrt(discrete_variance / effective_ess)
            and 0.5 <= draws.var() / discrete_variance <= 1.5
        )
        diagnostics = {
            "raw_numpyro_ess": raw_ess if np.isfinite(raw_ess) else None,
            "classic_split_r_hat": raw_rhat
            if raw_rhat is not None and np.isfinite(raw_rhat)
            else None,
            "fixture_admissible": admissible,
            "deterministic_moments_passed": moments_passed,
            "effective_sample_size_cap": 128,
            "discrete_mean": float(discrete_mean),
            "discrete_variance": float(discrete_variance),
            "analytic_mean": float(mean),
            "analytic_variance": float(variance),
            "sample_mean": float(draws.mean()) if np.isfinite(draws.mean()) else None,
            "sample_variance": float(draws.var()) if np.isfinite(draws.var()) else None,
            "divergences": result.divergences_per_chain,
            "nonfinite": result.nonfinite_values,
            "adequacy": result.adequacy_status,
            "provenance": identity.model_dump(mode="json"),
        }
        prefix.with_suffix(".result.json").write_text(
            json.dumps(diagnostics, indent=2, allow_nan=False)
        )
        return SBCFit(
            {"amplitude": draws},
            diagnostics,
            kind="mcmc",
            adequate=admissible,
            effective_sample_size=effective_ess,
        )

    print(  # noqa: T201 -- progress for bounded native fits
        "Running eight addressed native fits; calibration remains underpowered",
        file=sys.stderr,
        flush=True,
    )
    execution = run_sbc(
        prior,
        simulate,
        fit,
        estimands={"amplitude": SBCEstimand(lambda p: p["amplitude"], prior_sd=1.0)},
        observed=DATA,
        directory=directory / "sbc",
        replicate_ids=tuple(range(8)),
        seed=2026,
        provenance=provenance,
    )
    pits, contraction, diagnostics = load_replicates(directory / "sbc")
    report = aggregate(pits, contraction, n_failed=diagnostics["n_failed"])
    result = {
        "requested": execution.requested,
        "failed": execution.failed,
        "calibration": report,
        "gate": gate(report, max_flagged=0),
        "provenance": provenance.model_dump(mode="json"),
        "mcmc_admission_policy": {
            "minimum_raw_numpyro_ess": 100,
            "maximum_classic_split_r_hat": 1.05,
            "maximum_divergences": 0,
            "maximum_nonfinite": 0,
            "ess_bookkeeping_cap": 128,
            "mean_error_mcse_multiplier": 6,
            "sample_variance_ratio_bounds": [0.5, 1.5],
            "scope": (
                "Synthetic scalar Gaussian fixture only; not general MCMC assurance"
            ),
        },
        "qualification_scope": (
            "Synthetic fixed RK4 CPU float64 first derivatives; "
            "eight native fits are underpowered"
        ),
    }
    (directory / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    return result


def main() -> None:
    """Emit independent numerical receipts and an explicitly underpowered fit bank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = importlib.import_module("jax.experimental").enable_x64
    with enable_x64():
        report = run_example(args.directory)
    print(json.dumps({"requested": report["requested"], "failed": report["failed"]}))  # noqa: T201
    if report["failed"]:
        msg = "Native fit failures retained in the calibration ledger"
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
