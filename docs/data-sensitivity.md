# Data-dependent calibration and power sensitivity

Parameter ranks can be uniform even when an estimator always returns the prior.
`SBCDataQuantity` applies the same function to the generating parameter and each
posterior draw, using the exact simulated observations in both calls. For example,
the joint log likelihood can expose an estimator that ignores its observations.
The caller supplies the likelihood, masks and factorization. This callback does
not declare a parameter prior standard deviation, so no contraction is fabricated
for a data-dependent quantity. Declare atoms explicitly when ties are possible.

```python
from op_infer.sbc import SBCDataQuantity

quantity = SBCDataQuantity(lambda parameter, data: parameter["theta"] - data[0])
```

Run `python examples/data_dependent_sbc.py OUTPUT` with the study extra. The fixed
1000-replicate positive and ignored-data controls retain every replicate and their
aggregate readings. Parameter ranks pass in the negative control; likelihood
ranks flag it. A constant quantity checks the randomized tie rule. These controls
qualify this synthetic case, rather than every possible data transformation.
Callback errors remain failed replicates in the complete planned denominator.
Changing a quantity's kind changes the immutable resume contract.

Two existing implementations provide the data-dependent interface references:
[sbi's `run_sbc(reduce_fns)`](https://sbi.readthedocs.io/en/stable/api_reference/_autosummary/sbi.diagnostics.run_sbc.html)
and [SBC's `compute_dquants`](https://github.com/hyunjimoon/SBC/blob/6fd1baffdc515ffaee581ca2cac88e5636435ac4/R/derived-quantities.R).
Both evaluate derived quantities on simulated observations and posterior draws.

## Sensitivity to a specified density factor

`op_infer.adapters.sensitivity.power_scaling_sensitivity` accepts aligned
chain-by-draw host NumPy arrays: a scalar reporting quantity and a log prior or
selected log-likelihood factor. The required content reference describes the
factor, coordinates and base measure, transformations and observation masks.
Power perturbations depend on this declaration. A prior density in transformed
coordinates generally defines a different perturbation.

Install the diagnostics extra. The adapter delegates PSIS power weights and the
cumulative Jensen–Shannon sensitivity to native ArviZ Stats array kernels; native
SciPy normalizes the weights. Its two public implementation references are
[ArviZ Stats `psense`](https://python.arviz.org/projects/stats/en/latest/api/generated/arviz_stats.psense.html)
and [priorsense power-scaling sensitivity](https://mc-stan.org/priorsense/reference/powerscale-sensitivity.html).
No sampler, importance smoother or CJS estimator is reimplemented here.

The result retains normalized read-only weights, input and implementation hashes,
versions, perturbations and raw upper-tail diagnostics. The native power kernel
estimates its own relative efficiency. The supplied relative efficiency applies
only to the separate raw-tail diagnostics. Constant factors have exactly uniform
weights and undefined tail shape; constant quantities have exactly zero CJS
sensitivity. Those exact identities are labelled separately from native estimates.
Nonfinite native diagnostic values remain undefined. Unexpected kernel failures
propagate; retain inputs and failed attempts before calling. There is no plain
importance fallback, universal diagnostic gate, automatic refit or adequacy claim.

`just qualify-sensitivity` checks both prior and likelihood tilts against exact
Gaussian posterior means and variances. A separate integration of analytic
Gaussian CDFs checks CJS magnitude and direction. These are bounded synthetic
references. Sensitivity does not replace posterior calibration, information gain,
subject-matter prior assessment or an independently qualified refit.
