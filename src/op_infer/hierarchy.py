"""Portable non-centred Normal random effects and retained population averages.

The independent latent prior owns the inference density. Decoding it does not
provide a density in physical coordinates or silently add a Jacobian.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from array_api_compat import array_namespace
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from op_infer.posterior import ArtifactReference, ErrorComponent
from op_infer.priors import Beta, JointPrior, Normal, PriorParameter

if TYPE_CHECKING:
    from collections.abc import Mapping

    from op_infer.priors import Distribution

__all__ = [
    "CorrelatedEffect",
    "CorrelatedNormalHierarchy",
    "NormalHierarchy",
    "PopulationEstimate",
    "population_indicator_mean",
]

type _Identifier = Annotated[
    str, StringConstraints(pattern=r"\A[A-Za-z_][A-Za-z0-9_]*\z")
]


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


class CorrelatedEffect(BaseModel):
    """One individual-level parameter in a correlated hierarchy.

    ``family='lognormal'`` exponentiates the effect, so ``location`` and
    ``log_scale`` then describe its logarithm.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    name: _Identifier
    location: Normal
    log_scale: Normal
    family: Literal["normal", "lognormal"] = "normal"


class CorrelatedNormalHierarchy(BaseModel):
    """Non-centred multivariate Normal effects with an LKJ correlation prior.

    Each individual has one value of every declared effect. With population
    locations ``m``, scales ``s`` and correlation Cholesky factor ``L``, the
    effects are ``m + s * (L @ z)`` for standard Normal ``z``. Correlations apply
    to the logarithms of lognormal effects.

    The correlation matrix has the LKJ density proportional to
    ``det(R) ** (concentration - 1)``. It is declared through independent Beta
    coordinates ``b``, where ``2 b - 1`` is a canonical partial correlation
    (Lewandowski, Kurowicka and Joe, 2009). All sites are therefore scalars of the
    ordinary ``JointPrior``, and no extra Jacobian is needed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    name: _Identifier
    size: Annotated[int, Field(ge=1)]
    effects: Annotated[tuple[CorrelatedEffect, ...], Field(min_length=2)]
    concentration: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 2.0

    @model_validator(mode="after")
    def _unique_names(self) -> CorrelatedNormalHierarchy:
        names = [effect.name for effect in self.effects]
        if len(set(names)) != len(names):
            msg = "Correlated effect names must be unique"
            raise ValueError(msg)
        # Joined names such as a + b_c and a_b + c could still coincide.
        if len(set(self._site_names())) != len(self._site_names()):
            msg = "Correlated effect names produce duplicate latent sites"
            raise ValueError(msg)
        return self

    def _pairs(self) -> tuple[tuple[int, int], ...]:
        """Order correlation sites by row, then column, below the diagonal."""
        return tuple(
            (row, column)
            for row in range(1, len(self.effects))
            for column in range(row)
        )

    def _site_names(self) -> tuple[str, ...]:
        names = [effect.name for effect in self.effects]
        return (
            *(f"{self.name}_{name}_location" for name in names),
            *(f"{self.name}_{name}_log_scale" for name in names),
            *(
                f"{self.name}_partial_{names[column]}_{names[row]}"
                for row, column in self._pairs()
            ),
            *(f"{self.name}_{name}_z_{i}" for i in range(self.size) for name in names),
        )

    @property
    def latent_prior(self) -> JointPrior:
        """Declare locations, log-scales, partial correlations and individual sites."""
        count = len(self.effects)
        laws: tuple[Distribution, ...] = (
            *(effect.location for effect in self.effects),
            *(effect.log_scale for effect in self.effects),
            *(
                Beta(concentration1=shape, concentration0=shape)
                for shape in (
                    self.concentration + (count - 2 - column) / 2
                    for _row, column in self._pairs()
                )
            ),
            *(Normal() for _ in range(self.size * count)),
        )
        return JointPrior(
            parameters=tuple(
                PriorParameter(name=name, distribution=law)
                for name, law in zip(self._site_names(), laws, strict=True)
            )
        )

    @property
    def reference(self) -> ArtifactReference:
        """Identify effects, population size and all hyperprior settings."""
        return ArtifactReference.from_bytes(
            self.model_dump_json().encode(), kind="correlated-normal-hierarchy-v1"
        )

    def _native(self, coordinates: Mapping[str, Any]) -> tuple[Any, list[Any]]:
        names = self._site_names()
        if set(coordinates) != set(names):
            msg = "Coordinates must contain exactly the hierarchy's latent sites"
            raise ValueError(msg)
        values = [coordinates[name] for name in names]
        xp = array_namespace(*values)
        if any(tuple(v.shape) != tuple(values[0].shape) for v in values):
            msg = "Hierarchy coordinate batch shapes must match exactly"
            raise ValueError(msg)
        if any(not xp.isdtype(v.dtype, "real floating") for v in values):
            msg = "Hierarchy coordinates require real floating dtypes"
            raise TypeError(msg)
        return xp, values

    def correlation_cholesky(self, coordinates: Mapping[str, Any]) -> Any:  # noqa: ANN401
        """Return the lower Cholesky factor of the correlation matrix.

        The factor has shape ``(*batch, effects, effects)`` with unit-length rows
        in declared effect order. Multiply it by its transpose for correlations.
        """
        xp, values = self._native(coordinates)
        count = len(self.effects)
        partial = values[2 * count : 2 * count + len(self._pairs())]
        zero, one = xp.zeros_like(values[0]), xp.ones_like(values[0])
        rows = [xp.stack([one, *(zero for _ in range(count - 1))], axis=-1)]
        for row in range(1, count):
            entries, remaining = [], one
            for column in range(row):
                site = partial[self._pairs().index((row, column))]
                entries.append((2.0 * site - 1.0) * remaining)
                # sqrt(1 - (2 b - 1)**2), without cancellation near b = 0 or 1.
                remaining = remaining * 2.0 * xp.sqrt(site * (1.0 - site))
            padding = (zero for _ in range(count - 1 - row))
            rows.append(xp.stack([*entries, remaining, *padding], axis=-1))
        return xp.stack(rows, axis=-2)

    def decode(self, coordinates: Mapping[str, Any]) -> Any:  # noqa: ANN401
        """Return effects with shape ``(*batch, size, effects)``.

        Coordinates must contain exactly this declaration's sites, with equal
        batch shapes and real floating dtypes. Extreme values can overflow or
        underflow to zero; retain that numerical failure in the inference ledger.
        """
        xp, values = self._native(coordinates)
        count = len(self.effects)
        location = xp.stack(values[:count], axis=-1)[..., None, :]
        scale = xp.exp(xp.stack(values[count : 2 * count], axis=-1))[..., None, :]
        flat = values[-self.size * count :]
        z = xp.stack(
            [
                xp.stack(flat[i * count : (i + 1) * count], axis=-1)
                for i in range(self.size)
            ],
            axis=-2,
        )
        factor = self.correlation_cholesky(coordinates)
        effects = location + scale * xp.matmul(z, xp.matrix_transpose(factor))
        return xp.stack(
            [
                xp.exp(effects[..., i])
                if effect.family == "lognormal"
                else effects[..., i]
                for i, effect in enumerate(self.effects)
            ],
            axis=-1,
        )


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
