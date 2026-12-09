# Normal AR(1) observations

`observe.AR1NormalObservation` adds stationary Normal residuals to
`offset + slope * latent`. The last axis is a fixed, equally spaced time grid;
leading axes are batches. The configured `scale` is the marginal standard
deviation. The innovation standard deviation is `scale * sqrt(1-rho**2)`, and
the residual covariance at indices i and j is `scale**2 * rho**abs(i-j)`.
Correlation is a fixed configuration value strictly between -1 and 1.

```python
import numpy as np
from op_infer.observe import AR1NormalObservation
from op_infer.rng import RandomKey

sensor = AR1NormalObservation(rho=0.6, scale=0.5)
latent = np.zeros(5)
observed = sensor.sample(latent, RandomKey(seed=52, stream="measurement"))
observed[2] = np.nan
mask = np.isfinite(observed)
joint_log_density = sensor.log_prob(latent, observed, mask=mask).sum()
```

Missing entries are marginalized out. For consecutive observed positions
separated by d original grid steps, the conditional residual mean is
`rho**d * previous_observed_residual`, with variance
`scale**2 * (1-rho**(2*d))`. The first observed position uses the stationary
marginal law. An entirely missing trajectory contributes zero. Masked means
and observations may contain NaNs; a nonfinite selected cell makes the joint
outcome impossible. The missingness process itself is not modeled.

Keep omitted positions on the original time axis and mask them. Compressing a
gapped trajectory changes the assumed correlation. The boolean mask must match
the complete broadcast batch/time shape; broadcasting cannot expand the declared
latent time axis. Continuous-time correlation and irregular physical time steps
require a different declaration.

The returned per-time values are conditional factors of one joint density.
They are not independent per-time predictive units. Use the whole trajectory as
a dependent cluster, or construct a separately justified conditioning/refit
procedure before a time-wise comparison. Treating these conditional factors as
independent marginal units, including for ordinary independent-unit LOO, would
change the target.

Scoring delegates conditional Normal kernels to SciPy, NumPyro or Torch. Sampling
composes the existing native independent Normal generator with the stationary
linear AR(1) map, preserving its addressed RNG policy. No inference sampler is
added. At rho=0, both scoring and sampling delegate directly to the existing iid
Normal law and reproduce its values.

Independent qualification compares arbitrary fixed missing patterns against full
multivariate-Normal conditioning; checks stationary sample covariance and expected
joint-score entropy; and compares JAX JIT/Torch gradients and Hessians against the
observed covariance precision. CPU float32/64 are covered. Choose precision that
resolves the configured covariance, especially near the correlation boundaries;
no flooring, jitter or correction of invalid geometry is supplied. GPU execution,
inferred correlation, censoring, and correlated count/log-normal observations
have no qualification from these checks.

[Observation issue #6](https://github.com/ACCIDDA/op_infer/issues/6) remains open
for the other dependence/censoring/curvature extensions.
