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

## Correlated effects

`CorrelatedNormalHierarchy` declares several effects per individual that vary
together, such as growth rate, clearance rate and initial level. Effects follow a
multivariate Normal distribution, and each one can be log-normal instead.

```python
from op_infer.hierarchy import CorrelatedEffect, CorrelatedNormalHierarchy

correlated = CorrelatedNormalHierarchy(
    name="host",
    size=20,
    concentration=2.0,
    effects=(
        CorrelatedEffect(
            name="growth",
            location=Normal(loc=0.5, scale=0.5),
            log_scale=Normal(loc=-1.0, scale=0.5),
            family="lognormal",
        ),
        CorrelatedEffect(
            name="initial",
            location=Normal(loc=-2.0, scale=1.0),
            log_scale=Normal(loc=-0.5, scale=0.5),
        ),
    ),
)
values = correlated.latent_prior.sample(RandomKey(seed=53, stream="population"))
effects = correlated.decode(values)  # shape (20, 2), in declared effect order
factor = correlated.correlation_cholesky(values)
correlation = factor @ factor.T
```

The correlation matrix has an LKJ prior with density proportional to
`det(R) ** (concentration - 1)`. A concentration of 1 is uniform over correlation
matrices, and larger values favour weaker correlation. For log-normal effects the
correlation applies to their logarithms.

The prior is declared through independent scalar sites: locations, log-scales, one
Beta coordinate per pair of effects, and standard Normal individual coordinates. It
therefore works with `JointPrior`, the NumPyro NUTS adapter and SBC like any other
scalar prior. The Beta sites, named `<name>_partial_<a>_<b>`, are partial
correlations rescaled to (0, 1). With more than two effects they are not the
correlations themselves, so report `factor @ factor.T`. The sbi vector prior accepts
Normal sites only and refuses this declaration.

Every individual coordinate is a separate sampling site, so compilation time grows
with `size` times the number of effects. Compile once and reuse the program across
fits of the same size.

The non-centred form samples best when each individual is weakly informed. Mixing
slows as individuals become numerous and precisely measured, so check effective
sample size and allow more draws there.

### What the data can say about a correlation

With few individuals, the posterior correlation is mostly the prior. In the
[synthetic calibration example](hierarchical-qualification.md#correlated-effects)
the posterior SD of one correlation was, on average, 64% of the prior SD with 8
individuals and 31% with 40, even with precise measurements of each individual.

- Compare the posterior with the prior, and refit with another `concentration`. If
  the correlation moves with the prior, report that it is not identified.
- Noisy individual measurements weaken the information further. An effect that is
  poorly measured in every individual has a poorly determined correlation too.
- When a scale is close to zero, its correlations have almost no effect on the data
  and return to the prior.
- A correlation between posterior means of individual effects is not an estimate of
  the population correlation, because shrinkage changes it. Use the population
  parameter.

## Population observables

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
