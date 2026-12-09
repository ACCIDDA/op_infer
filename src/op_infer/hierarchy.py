"""Portable non-centred Normal random effects and retained population averages.

The independent latent prior owns the inference density. Decoding it does not
provide a density in physical coordinates or silently add a Jacobian.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from array_api_compat import array_namespace
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from op_infer.posterior import ArtifactReference, ErrorComponent
from op_infer.priors import JointPrior, Normal, PriorParameter

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["NormalHierarchy", "PopulationEstimate", "population_indicator_mean"]


class NormalHierarchy(BaseModel):
    """Infer location/log-scale and standard-Normal individual coordinates.

    ``family='lognormal'`` exponentiates each individual effect after the
    non-centred affine map. Location and scale then describe logarithmic effects.
    The flat scalar Normal sites lower through ``JointPrior`` to native NumPyro
    and the existing sbi vector prior; the caller owns the likelihood/simulator.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    name: Annotated[str, StringConstraints(pattern=r"\A[A-Za-z_][A-Za-z0-9_]*\z")]
    size: Annotated[int, Field(ge=1)]
    location: Normal
    log_scale: Normal
    family: Literal["normal", "lognormal"] = "normal"

    @property
    def latent_prior(self) -> JointPrior:
        """Declare the ordered, independent non-centred inference coordinates."""
        return JointPrior(
            parameters=(
                PriorParameter(
                    name=f"{self.name}_location", distribution=self.location
                ),
                PriorParameter(
                    name=f"{self.name}_log_scale", distribution=self.log_scale
                ),
                *(
                    PriorParameter(name=f"{self.name}_z_{i}", distribution=Normal())
                    for i in range(self.size)
                ),
            )
        )

    @property
    def reference(self) -> ArtifactReference:
        """Identify physical family, population size and all hyperprior settings."""
        return ArtifactReference.from_bytes(
            self.model_dump_json().encode(), kind="normal-hierarchy-v1"
        )

    def decode(self, coordinates: Mapping[str, Any]) -> Any:  # noqa: ANN401
        """Return batch-by-individual effects, preserving native array graphs.

        Coordinates must contain exactly this declaration's sites, with equal
        batch shapes and real floating dtypes. Extreme values can overflow or
        underflow to zero; retain that numerical failure in the inference ledger.
        """
        if set(coordinates) != set(self.latent_prior.parameter_names):
            msg = "Coordinates must contain exactly the hierarchy's latent sites"
            raise ValueError(msg)
        values = [coordinates[name] for name in self.latent_prior.parameter_names]
        xp = array_namespace(*values)
        if any(tuple(v.shape) != tuple(values[0].shape) for v in values):
            msg = "Hierarchy coordinate batch shapes must match exactly"
            raise ValueError(msg)
        if any(not xp.isdtype(v.dtype, "real floating") for v in values):
            msg = "Hierarchy coordinates require real floating dtypes"
            raise TypeError(msg)
        z = xp.stack(values[2:], axis=-1)
        effects = values[0][..., None] + xp.exp(values[1][..., None]) * z
        return xp.exp(effects) if self.family == "lognormal" else effects


class PopulationEstimate(BaseModel):
    """A fixed iid indicator bank's estimate and empirical Monte Carlo SE.

    The SE is an estimate, never a guaranteed error bound. In particular zero
    empirical variance does not prove zero integration error.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    estimate: float
    mcse: float
    count: int
    draws: ArtifactReference
    observable: ArtifactReference
    error: ErrorComponent


def population_indicator_mean(
    indicators: np.ndarray[Any, Any],
    *,
    draws: ArtifactReference,
    observable: ArtifactReference,
) -> PopulationEstimate:
    """Average a retained one-dimensional iid binary population-observable bank.

    The caller supplies independent population draws, their artifact identity,
    and the observable identity. Correlated, importance-weighted, quasi-random
    or posterior draws require a different uncertainty calculation. No draw is
    filtered or silently retried.
    """
    values = np.asarray(indicators)
    if (
        values.dtype.kind not in "biuf"
        or values.ndim != 1
        or len(values) < 2
        or not np.all((values == 0) | (values == 1))
    ):
        msg = "Provide at least two finite binary iid indicator values"
        raise ValueError(msg)
    values = values.astype(np.float64)
    controls = ArtifactReference.from_bytes(
        json.dumps({"count": len(values), "method": "iid-indicator-mean-v1"}).encode(),
        kind="population-monte-carlo-controls-v1",
    )
    evidence = ArtifactReference.from_bytes(values.tobytes(), kind="indicator-bank-v1")
    return PopulationEstimate(
        estimate=float(values.mean()),
        mcse=float(values.std(ddof=1) / np.sqrt(len(values))),
        count=len(values),
        draws=draws,
        observable=observable,
        error=ErrorComponent(
            kind="monte_carlo",
            status="specified",
            reason="Fixed iid bank; empirical standard error is not an error bound",
            controls=controls,
            evidence=evidence,
        ),
    )
