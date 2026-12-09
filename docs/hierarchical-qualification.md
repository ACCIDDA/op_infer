# Synthetic hierarchical inference qualification

The examples in this guide qualify two fixed synthetic models. They do not
certify another hierarchical posterior, survey design or scientific analysis.
Install the `numpyro`, `diagnostics` and `study` extras to run them.

## Two-level Normal model

`examples/hierarchical_inference.py` lowers the declared non-centred Normal
hierarchy to native NumPyro sites. Six individual effects share a population
mean and log-scale; each individual has two independent Normal measurements.
Both population parameters and the individual latent coordinates are inferred.

Every fit runs native NUTS with two sequential chains, 512 warmup iterations and
1,024 retained transitions per chain. The complete native call is compiled with
JAX; the function constructs fresh MCMC state and includes warmup on every
execution. No adapted state passes between replicates. Tests check addressed
replay, sensitivity to dynamic data, and a separately executed unwrapped native
fit. [NumPyro owns the sampler and its controls](https://num.pyro.ai/en/stable/mcmc.html).

Before fitting, the example retains the actual truth, observations, source and
version references, settings and RNG address. Raw chain/draw samples and sampler
statistics precede diagnostics. All scalar latent sites and the first physical
individual effect receive native rank R-hat and bulk/tail ESS diagnostics. The
fixed rule requires no divergences, rank R-hat at most 1.05, and each ESS at
least 100. No failure is retried, filtered or relabeled as an independent sample.

An independent reference integrates the population mean and individual effects
analytically using Gaussian conditioning, leaving a one-dimensional integral
over log-scale. Two whole-real-line quadratures at tolerances 1e-9 and 1e-11 retain
their raw integrals and native error estimates. Separate tests compare the
result with full covariance-block conditioning and grid integration. Mean
agreement uses six estimated Monte Carlo standard errors and a small numerical
allowance. The ESS-based scale and quadrature error estimates are diagnostics,
not rigorous error bounds.

```shell
python examples/hierarchical_inference.py NEW_DIRECTORY --replicates 1100
```

The bank records all planned replicates and retains failures in the denominator.
The reporting quantities are population mean, population log-scale and the first
individual's physical effect. The fixed gate uses 20 bins, BH-adjusted tests at
level 0.05, no flagged quantities, at most 5% failed replicates and a power floor
of 1,000 successful replicates. The existing SBC runner caps retained rank draws
by estimated ESS; that bookkeeping does not establish independence. A small run
can check execution but is explicitly underpowered and cannot establish
calibration. A powered pass is a check of this finite bank, not a general proof.
Use an external runtime limit and preserve incomplete banks if interrupted.

## Population observables and survey timing

`examples/survey_identification.py` models positive counts in independent
cross-sectional samples at times 4 and 12. Among infected individuals, waning
rates are log-normal with fixed log standard deviation 0.6 and an inferred log
location. Initial titre 10 and cutoff 1 make positivity equivalent to
`waning_rate * time < log(10)`; uninfected individuals are below the cutoff.
Attack probability multiplies the corresponding population CDF.

The fitted binomial likelihood uses the analytic CDF, so random integration
noise does not change its target. A separate fixed bank of 100,000 iid waning
rates demonstrates `population_indicator_mean`, its recorded Monte Carlo
`ErrorComponent` and agreement with the closed form. Its empirical standard
error is an estimate; zero empirical variance would not prove exactness.

```shell
python examples/survey_identification.py NEW_DIRECTORY
```

The same first survey is used in both fits. The second sample is independent,
not a second measurement on the same participants. Priors, synthetic truth,
counts, addressed generation/fitting keys, native samples and diagnostics are
retained. The same exact integer counts use the floating likelihood dtype during
native evaluation, avoiding the older JAX/NumPyro integer-tangent boundary. Refined and enlarged two-dimensional quadrature grids independently
check posterior moments. The fixed demonstration requires a positive one-survey
attack/waning correlation above 0.7 and two-survey posterior variances at most
half their one-survey values, alongside the inference/reference checks.
Contraction supplies the learning comparison; this is not a general
identifiability proof or a Fisher-information claim.

## Continuous checks and limits

`just qualify-hierarchy` runs the independent reference/native execution tests.
CI runs those tests and both examples on current and declared minimum native
inference/diagnostic dependencies, uploading raw artifacts even on failure.
The eight-fit CI SBC bank is an underpowered execution check. A separately
retained full bank is needed to assess the power-floor gate.

Only CPU float 64 is covered. There is no GPU, arbitrary hierarchy, correlated
bleed, imperfect-assay, inferred log-scale survey or cross-version bitwise
replay qualification from these examples.
