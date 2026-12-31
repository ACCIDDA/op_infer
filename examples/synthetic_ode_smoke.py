"""Finite native-smoke composition for issue #147, with fail-stop checked proposals.

This example's guard has no density contribution. It observes the checked primal
forward boundary; it does not certify every backward-pass primitive or adequacy.
No fits, simulation banks or training are run on import.
"""

from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from synthetic_ode import CHANNELS, PLAN, PRIOR, SyntheticProblem

from op_infer.observe import CensoredNormalObservation
from op_infer.priors import Normal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_effect_api: Any = jax
io_callback = importlib.import_module("jax.experimental").io_callback


@dataclass(frozen=True)
class ProposalGuard:
    """Durably record the first invalid checked proposal, then close its attempt.

    Each fresh worker owns a new directory. A successful valid evaluation writes
    nothing. Failure records contain only small Boolean/integer diagnostics.
    """

    directory: Path

    def check(self, valid: Any, flags: Any) -> None:  # noqa: ANN401 -- stopped native metadata
        """Keep an ordered effect outside the pure inner-unit vmap."""
        io_callback(
            self._host,
            None,
            jax.lax.stop_gradient(valid),
            jax.lax.stop_gradient(flags.astype(jnp.int32)),
            ordered=True,
        )

    def _host(self, valid: Any, flags: Any) -> None:  # noqa: ANN401 -- native callback boundary
        path = self.directory / "numerical-failure.json"
        if bool(valid) and not path.exists():
            return
        record = {
            "status": "failed",
            "policy": "checked-primal-forward-and-likelihood; no numerical truncation",
            "flags": np.asarray(flags, dtype=np.int32).tolist(),
        }
        # A prior failure closes this process attempt. Never rewrite its cause.
        try:
            with path.open("x") as output:
                json.dump(record, output, allow_nan=False)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            descriptor = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except FileExistsError:
            pass
        msg = "Synthetic checked proposal failed; numerical-failure.json retained"
        raise RuntimeError(msg)


def checked_likelihood(
    problem: SyntheticProblem,
    theta: Any,  # noqa: ANN401 -- seven-coordinate native array
    guard: ProposalGuard | None,
) -> Any:  # noqa: ANN401 -- native scalar result
    """Score one pure checked trajectory and optionally enforce its finite flags."""
    values, flags = problem.evaluate(theta)
    grid = problem.cohort.time_grid()
    arguments = problem.cohort.scoring_arguments(jnp)
    total = jnp.asarray(0.0, dtype=theta.dtype)
    for channel, component in (("log_x", 2), ("z", 1)):
        law = CensoredNormalObservation(scale=PLAN["observations"][channel]["scale"])
        terms = law.log_prob(
            grid.select(channel, values[..., component]),
            arguments["observed"][channel],
            mask=arguments["masks"][channel],
            **arguments["cell_data"][channel],
        )
        total = total + jnp.sum(terms)
    prior = PRIOR.log_prob(dict(zip(PRIOR.parameter_names, theta, strict=True)))
    codes = jnp.concatenate(
        (
            flags.reshape(-1),
            jnp.isfinite(theta),
            jnp.stack(
                (jnp.isfinite(total), jnp.isfinite(prior), jnp.isfinite(prior + total))
            ),
        )
    )
    if guard is not None:
        guard.check(jnp.all(codes), codes)
    return total


def native_model(
    problem: SyntheticProblem, guard: ProposalGuard | None
) -> Callable[[], None]:
    """Compose native scalar Normal sites and one likelihood factor, without replay."""
    numpyro = importlib.import_module("numpyro")
    distributions = importlib.import_module("numpyro.distributions")

    def model() -> None:
        values = []
        for parameter in PRIOR.parameters:
            law = parameter.distribution
            if not isinstance(law, Normal):
                msg = "Synthetic smoke declares only scalar Normal latent priors"
                raise TypeError(msg)
            values.append(
                numpyro.sample(parameter.name, distributions.Normal(law.loc, law.scale))
            )
        theta = jnp.stack(values)
        numpyro.factor("reported_cohort", checked_likelihood(problem, theta, guard))

    return model


def restricted_model(
    problem: SyntheticProblem, guard: ProposalGuard | None
) -> Callable[[], None]:
    """Create exactly two varying native sites, without five fixed-prior constants."""
    numpyro = importlib.import_module("numpyro")
    distributions = importlib.import_module("numpyro.distributions")

    def model() -> None:
        mu = numpyro.sample("rate_location", distributions.Normal(-0.75, 0.2))
        origin = numpyro.sample("origin_latent", distributions.Normal(0.0, 1.0))
        theta = jnp.concatenate(
            (mu[None], jnp.asarray((np.log(0.15), 0.2, -0.7, 0.5, 1.1)), origin[None])
        )
        numpyro.factor("reported_cohort", checked_likelihood(problem, theta, guard))

    return model


def synchronize(value: object) -> None:
    """Always attempt leaf and effect drains; preserve both original exceptions."""
    errors: list[BaseException] = []
    try:
        _effect_api.block_until_ready(value)
    except BaseException as error:  # noqa: BLE001 -- drain the other effect before raising
        errors.append(error)
    try:
        _effect_api.effects_barrier()
    except BaseException as error:  # noqa: BLE001 -- retain secondary asynchronous failure
        errors.append(error)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        msg = "Native leaf and effect synchronization failed"
        raise BaseExceptionGroup(msg, errors)


def features(problem: SyntheticProblem) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Use the existing unit-set encoding, retaining reporting context and masks."""
    return problem.cohort.features(
        columns=dict.fromkeys(CHANNELS, ("status", "lower_limit"))
    )
