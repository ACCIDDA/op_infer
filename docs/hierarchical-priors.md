# Hierarchical priors and population observables

`op_infer.hierarchy.NormalHierarchy` declares non-centred Normal or log-normal
individual effects with inferred population location and log standard deviation.
It provides independent, scalar Normal latent coordinates through the existing
`JointPrior`. Its native NumPyro sites and Torch vector law are suitable inputs to
the existing adapters. The caller still supplies a likelihood or simulator,
layout, provenance and fit qualification.

```python
import numpy as np
from op_infer.hierarchy import NormalHierarchy
from op_infer.priors import Normal
from op_infer.rng import RandomKey

hierarchy = NormalHierarchy(
    name="waning",
    size=20,
    family="lognormal",
    location=Normal(loc=-1.0, scale=0.5),
    log_scale=Normal(loc=-1.0, scale=0.5),
)
coordinates = hierarchy.latent_prior.sample(RandomKey(seed=52, stream="population"))
rates = hierarchy.decode(coordinates)
```

The inference density is the latent joint prior: population location, population
log-scale and standard-Normal individual coordinates. `decode` preserves NumPy,
JAX or Torch arrays and their native graphs. It returns an individual event axis
after any batch axes. It does not evaluate a physical-coordinate density. A caller
that changes the inference coordinates must account for the corresponding
Jacobian itself. The declaration's reference includes the physical transform and
population size; the latent-prior reference alone does not identify them. Extreme
coordinates can overflow or underflow: a scale or log-normal effect can become
zero numerically. No flooring or degenerate-law interpretation is supplied; the
caller must retain and handle such numerical failures.

For independent population draws, an indicator such as
`initial_titer * exp(-rate * time) > cutoff` can be averaged with
`population_indicator_mean`. Supply artifact references for the actual draws and
observable. The result retains their identities, the fixed draw count, empirical
Monte Carlo standard error and a separate `ErrorComponent`. Every indicator is
included; nonbinary or nonfinite values fail. This calculation does not apply to
correlated posterior draws, importance weights or quadrature nodes. Its empirical
standard error is not a bound, and zero empirical variance does not establish zero
integration error.

A binomial cross-sectional likelihood can use the resulting probability through
the existing observation model. It remains conditional on the population
parameters and numerical integration settings: an individual trajectory's
indicator is not the population probability. Keep survey sampling uncertainty
separate from numerical Monte Carlo uncertainty.

Independent checks compare the decoded Normal/log-normal conditional densities
and Jacobians against SciPy, compare native latent prior densities, preserve native
differentiation, and compare a synthetic log-normal waning observable against its
closed-form CDF within a fixed empirical Monte Carlo error threshold. They do not
qualify hierarchical posterior calibration, attack-rate/waning identification,
or the one-survey versus two-survey fitting example. Those acceptance criteria
remain tracked in [#62](https://github.com/ACCIDDA/op_infer/issues/62).

[Native fitting, SBC and survey-identification examples](hierarchical-qualification.md)
provide separate synthetic qualification; declaration conformance alone is not
inference qualification.
