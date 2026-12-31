"""Fit one declared cohort with two observation channels by NUTS and by NPE.

Each host has log10 viral loads, censored at a limit of detection, and antibody
wells counted positive out of eight. The channels were measured at different
times and some hosts miss one of them. Both estimators use the same
``StatisticalModel`` and aligned cohort, and are compared with a grid posterior.

    python examples/unit_channels.py nuts
    python examples/unit_channels.py npe

The first needs the numpyro extra and the second the sbi extra.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from array_api_compat import array_namespace
from scipy.stats import binom, norm

from op_infer.cohort import ChannelLayout, ChannelRecords, CohortLayout, UnitCohort
from op_infer.forward import CallableForward, ForwardDesign
from op_infer.observe import IIDObservation
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    LikelihoodTargetReference,
    Provenance,
    Qualification,
)
from op_infer.priors import JointPrior, Normal, PriorParameter
from op_infer.rng import RandomKey, SimulationStreams
from op_infer.simulation import ObservationChannel, StatisticalModel

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

PRIOR = JointPrior(
    parameters=(
        PriorParameter(name="peak", distribution=Normal(loc=6.0, scale=1.0)),
        PriorParameter(name="clearance", distribution=Normal(loc=0.5, scale=0.15)),
    )
)
CHANNELS = (
    ObservationChannel(
        "load", "log_load", IIDObservation(family="normal", scale=0.8, lower_limit=2.0)
    ),
    ObservationChannel(
        "wells", "positive", IIDObservation(family="binomial", trials=8)
    ),
)
LAYOUT = CohortLayout(
    units=("host-1", "host-2", "host-3", "host-4"),
    channels=(ChannelLayout(name="load", size=3), ChannelLayout(name="wells", size=2)),
)
# Invented measurements. host-3 has no antibody samples and host-4 one of each.
RECORDS = {
    "load": ChannelRecords(
        units=("host-1", "host-1", "host-1", "host-2", "host-2", "host-3", "host-4"),
        times=[1.0, 4.0, 9.0, 2.0, 6.0, 3.0, 5.0],
        values=[6.1, 3.9, 2.0, 5.2, 2.9, 4.1, 4.0],
    ),
    "wells": ChannelRecords(
        units=("host-1", "host-1", "host-2", "host-4"),
        times=[4.0, 12.0, 8.0, 5.0],
        values=[3, 8, 7, 5],
    ),
}
COHORT = LAYOUT.align(RECORDS)


def _reference(value: object, kind: str) -> ArtifactReference:
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True).encode(), kind=kind
    )


def forward(
    theta: Mapping[str, Any], cohort: object, _key: RandomKey
) -> dict[str, Any]:
    """Compute both latent curves on one merged time grid per host.

    Leading axes of the parameters are batch axes.

    Raises:
        TypeError: The design does not hold an aligned cohort.
    """
    if not isinstance(cohort, UnitCohort):
        msg = "The design input must be an aligned cohort"
        raise TypeError(msg)
    grid = cohort.time_grid()
    xp = array_namespace(theta["peak"])
    times = xp.asarray(np.array(grid.times), dtype=theta["peak"].dtype)
    removed = theta["clearance"][..., None, None] * times
    positive = 1.0 / (1.0 + xp.exp(2.0 - removed))
    return {
        "log_load": grid.select("load", theta["peak"][..., None, None] - removed),
        "positive": grid.select("wells", positive),
    }


def provenance(
    stage: str,
    settings: ArtifactReference,
    versions: tuple[BackendVersion, ...],
) -> Provenance:
    """Identify the prior, cohort, both observation laws and this source file."""
    source = ArtifactReference.from_bytes(Path(__file__).read_bytes(), kind="source")
    target = _reference(
        [channel.model.reference.digest for channel in CHANNELS]
        + [PRIOR.reference.digest, COHORT.reference.digest, source.digest],
        "unit-channels-target-v1",
    )
    return Provenance(
        schema_version=1,
        prior=PRIOR.reference,
        design=COHORT.reference,
        simulator=source,
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Compared with a grid posterior for this data set only",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage=stage,
        estimator_settings=settings,
        backend_versions=versions,
        commit=source,
    )


def statistical_model() -> tuple[StatisticalModel, ForwardDesign]:
    """Compose the forward, prior and both channels for this cohort."""
    base = provenance(
        "declaration",
        _reference("no estimator", "settings"),
        (BackendVersion(name="numpy", version=np.__version__),),
    )
    structure = _reference("load=peak-clearance*t; wells=logistic", "model")
    model = StatisticalModel(
        CallableForward(
            forward,
            PRIOR.parameter_names,
            ("log_load", "positive"),
            base.with_structural_model(structure),
        ),
        PRIOR,
        CHANNELS,
    )
    return model, ForwardDesign(COHORT.reference, COHORT)


def grid_posterior(points: int = 301) -> dict[str, tuple[float, float]]:
    """Approximate posterior moments using independent SciPy row likelihoods."""
    axes = {
        "peak": np.linspace(1, 11, points),
        "clearance": np.linspace(-0.3, 1.3, points),
    }
    mesh = dict(zip(axes, np.meshgrid(*axes.values(), indexing="ij"), strict=True))
    log_weight = np.zeros((points, points))
    for time, value in zip(RECORDS["load"].times, RECORDS["load"].values, strict=True):
        mean = mesh["peak"] - mesh["clearance"] * time
        log_weight += (
            norm.logcdf(2.0, mean, 0.8)
            if value == 2.0
            else norm.logpdf(value, mean, 0.8)
        )
    for time, value in zip(
        RECORDS["wells"].times, RECORDS["wells"].values, strict=True
    ):
        probability = 1.0 / (1.0 + np.exp(2.0 - mesh["clearance"] * time))
        log_weight += binom.logpmf(value, 8, probability)
    for site in PRIOR.parameters:
        log_weight = log_weight + site.distribution.scipy().logpdf(mesh[site.name])
    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    moments = {}
    for name, values in mesh.items():
        mean = float((weight * values).sum())
        moments[name] = (mean, float(np.sqrt((weight * (values - mean) ** 2).sum())))
    return moments


KEY = RandomKey(seed=20261231, stream="simulation")


def fit_with_nuts() -> dict[str, tuple[float, float]]:
    """Score the declared channels inside a native NumPyro model."""
    import jax.numpy as jnp  # noqa: PLC0415
    import numpyro  # noqa: PLC0415

    from op_infer.adapters.numpyro import (  # noqa: PLC0415
        NutsSettings,
        SiteLayout,
        fit_nuts,
        numpyro_backend_versions,
    )

    model, design = statistical_model()

    def native(arguments: dict[str, Any]) -> None:
        theta = {
            name: numpyro.sample(name, law)
            for name, law in PRIOR.numpyro_sites().items()
        }
        terms: dict[str, Any] = model.log_prob(theta, design, KEY, **arguments)
        for name, term in terms.items():
            numpyro.factor(f"{name}_log_prob", term.sum())

    settings = NutsSettings(
        key=RandomKey(seed=20261231, stream="nuts"),
        sites=tuple(SiteLayout(name=name) for name in PRIOR.parameter_names),
        num_warmup=500,
        num_samples=2000,
    )
    result = fit_nuts(
        native,
        settings=settings,
        provenance=provenance("nuts", settings.reference, numpyro_backend_versions()),
        model_args=(COHORT.scoring_arguments(jnp),),
    )
    return {
        draw.name: (
            float(np.asarray(draw.values).mean()),
            float(np.asarray(draw.values).std()),
        )
        for draw in result.posterior.draws
    }


# Fixed scales keep network inputs near one. Pure scaling keeps missing cells zero.
SCALES = np.asarray([1.0, 10.0, 5.0] * 3 + [1.0, 10.0, 8.0] * 2)


def training_bank(rows: int) -> tuple[NDArray[Any], NDArray[Any]]:
    """Simulate declared physical parameters and cohorts with these masks."""
    model, design = statistical_model()
    streams = SimulationStreams(seed=20261231, index=0)
    theta = PRIOR.sample(streams.parameters, sample_shape=(rows,))
    simulated: Any = model.simulate(theta, design, streams).measurements
    parameters = np.stack([theta[name] for name in PRIOR.parameter_names], axis=-1)
    return parameters, COHORT.features(simulated) / SCALES


def fit_with_npe(rows: int = 6000, epochs: int = 60) -> dict[str, tuple[float, float]]:
    """Train masked-cohort NPE on encoded cohorts and condition on the data."""
    import torch  # noqa: PLC0415

    from op_infer.adapters.sbi import (  # noqa: PLC0415
        NpeEnsemble,
        NpeSettings,
        fit_npe,
        npe_settings_reference,
        sbi_backend_versions,
    )

    theta, observations = training_bank(rows)
    settings = NpeSettings(
        key=RandomKey(seed=20261231, stream="npe"),
        parameter_names=PRIOR.parameter_names,
        n_max=len(LAYOUT.units),
        feature_dim=observations.shape[-1],
        latent_dim=32,
        embedding_dim=32,
        hidden_features=48,
        max_epochs=epochs,
    )
    fit = fit_npe(
        torch.asarray(theta, dtype=torch.float32),
        torch.asarray(observations, dtype=torch.float32),
        prior=PRIOR.torch_normal_vector(dtype=torch.float32),
        settings=settings,
        provenance=provenance(
            "npe", npe_settings_reference(settings), sbi_backend_versions()
        ),
    )
    posterior = NpeEnsemble((fit,)).sample(
        torch.asarray(COHORT.features() / SCALES, dtype=torch.float32),
        per_seed=4000,
        key=RandomKey(seed=20261231, stream="npe-draws"),
    )
    return {
        draw.name: (
            float(np.asarray(draw.values).mean()),
            float(np.asarray(draw.values).std()),
        )
        for draw in posterior.draws
    }


def main() -> None:
    """Print one estimator's posterior moments beside the grid reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estimator", choices=("nuts", "npe"))
    fitted = (
        fit_with_nuts() if parser.parse_args().estimator == "nuts" else fit_with_npe()
    )
    print(  # noqa: T201
        json.dumps({"grid": grid_posterior(), "fitted": fitted}, indent=2)
    )


if __name__ == "__main__":
    main()
