# An exact posterior and a deliberately small SBC bank

This vignette makes two checks visible: whether one fitted distribution agrees
with an independent analytic posterior, and what a complete but small
simulation-based calibration bank can establish. It uses a direct exact
posterior sampler, so a native fitting algorithm's convergence is not part of
this control.

## Define the reference problem

Let the prior be `theta ~ Normal(0, 1)` and let four observations be independent
`Normal(theta, 1)` variables. Completing the square gives posterior variance
`1/5` and posterior mean `sum(y)/5`. For the displayed observations
`[0.2, -0.1, 0.3, 0.4]`, the mean is 0.16 and the standard deviation is
approximately 0.4472.

The left panel compares 1,024 native NumPy draws from this exact posterior
with its analytic density. The right panel shows randomized-rank PIT values
from all 64 independently addressed prior-predictive replicates. Each replicate
generates its own parameter and observations, then uses the same exact
conditional-posterior formula.

![An exact Normal posterior density and 1,024 sampled draws on the left; all 64 SBC randomized-rank PIT values on the right, explicitly labelled underpowered.](assets/normal-sbc/figure.svg)

The dashed line is the expected count per bin under a uniform rank
distribution. It is not a simultaneous acceptance band. Random bin-count
fluctuations in this small histogram do not diagnose or rule out a fitting
defect.

--8<-- "docs/assets/normal-sbc/summary.txt"

## Interpret the retained result

The complete ledger has no failed replicates. Reopening the same bank resumes
all 64 existing records rather than treating them as fresh replicates. These
are useful execution and provenance controls, but the gate remains explicitly
underpowered. Its label, `underpowered pass`, does not establish calibrated
inference or adequate power against a specified alternative.

Agreement of the left panel with an exact density checks one observed-data
fixture. The rank panel instead averages over the declared prior-predictive
experiment. Neither supplies an application-specific prior, observation law,
replicate count or scientific threshold. Those choices need their own design
and validation.

## Reproduce and inspect

From a reviewed source checkout, use a fresh output directory:

```sh
uv sync --dev --extra study
just example-sbc /tmp/normal-sbc-new
uv run --no-sync python examples/illustrate_normal_sbc.py --check
```

To regenerate the vector figure with an optional plotting dependency:

```sh
uv run --no-sync --with matplotlib python examples/illustrate_normal_sbc.py
```

The executable retains source and estimator provenance, random addresses,
rank records, failures and resume outcomes. Changed scientific provenance
requires a new directory. The figure's [data](assets/normal-sbc/data.json),
[export manifest](assets/normal-sbc/manifest.json) and
[PDF](assets/normal-sbc/figure.pdf) are also available on this site.
Continue with the [compiled native-fit control](compiled-inference.md) when
testing an actual numerical forward and sampling algorithm, or with
[coverage planning](coverage-planning.md) when designing a larger experiment.
