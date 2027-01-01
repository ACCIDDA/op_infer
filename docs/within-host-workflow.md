# Within-host model, from equations to calibrated posteriors

This page follows one small problem through the whole stack: several hosts are
exposed at the same unknown time, their viral growth rates differ, and their viral
load is measured on a log scale with a limit of detection. op_system compiles the
equations, op_engine solves them for batches of parameter sets, and op_infer scores
the measurements and fits the model with NUTS and with a neural posterior estimator
(NPE). Simulation-based calibration (SBC) then checks both estimators.

The data are synthetic. The complete program is
[`examples/within_host_workflow.py`](https://github.com/ACCIDDA/op_infer/blob/main/examples/within_host_workflow.py).

## Model

For each host, $u$ is the log fraction of target cells left and $v$ the log viral load:

$$
\dot u = -e^{v}, \qquad \dot v = g_h e^{u} - c .
$$

The growth rate $g_h$ is lognormal across hosts, with unknown location and log scale.
The clearance rate $c$ is known, 3 per day. All hosts share an exposure time between day
−2 and day 0, when $v$ equals the log of the inoculum. One unit of load is $10^7$ copies
per mL, and the inoculum is $10^{-6}$ units.

| Parameter | Meaning | Prior |
| --- | --- | --- |
| `growth_location` | mean of $\log g_h$ across hosts | Normal(log 8, 0.2) |
| `growth_log_scale` | log of the SD of $\log g_h$ | Normal(log 0.15, 0.3) |
| `exposure` | exposure time is −2 days × logistic(`exposure`) | Normal(0, 1) |

The equations are written for log states on purpose. An explicit solver can push a
natural-scale viral load below zero at an extreme proposal, and its logarithm then ends
the fit. The [earlier smoke run](synthetic-native-smoke.md#recorded-finite-outcome) of
another example failed that way. Log states remove this cause, but proposals far outside
the prior can still fail.

Each measurement is the log10 load plus Normal noise with standard deviation 0.3.
Readings below 3 are reported as censored at 3. Hosts are sampled on different days, so
the cohort holds a padded array and a mask.

## Short version

This block compiles the model, solves it for 64 parameter sets at once, scores one
simulated cohort and differentiates the score. The test suite runs it. Start Python in
the repository's `examples/` directory.

```python
import jax
import jax.numpy as jnp
import numpy as np
from within_host_workflow import CHANNEL, PRIOR, build

from op_infer.rng import RandomKey

jax.config.update("jax_enable_x64", True)
problem = build()

sites = PRIOR.sample(RandomKey(seed=1, stream="guide/sites"), sample_shape=(64,))
reports = problem.simulate(sites, RandomKey(seed=1, stream="guide/noise"))
values, statuses = reports[:, 0], reports[:, 1]
observed = problem.cohort.masks[CHANNEL]
print(values.shape, f"{np.mean(statuses[:, observed] == -1):.0%} censored")

first = {name: jnp.asarray(value[0]) for name, value in sites.items()}
score, slope = jax.value_and_grad(problem.log_likelihood)(
    first, jnp.asarray(reports[0])
)
```

`reports` has shape `(sets, 2, hosts, days)`: the reported values and their censoring
statuses. Cells without a planned sample are NaN and never reach the likelihood.

## Fits

`nuts` samples every latent site: the two hierarchy parameters, one effect per host and
the exposure time. Chains start at prior medians. With NumPyro's default uniform starts,
the chains stayed in separate regions for some random keys, with an effective sample size
of 1 or 2. Starts that are close together make R-hat less able to detect several modes.

`npe` learns the three population parameters. Its training bank draws new host effects
for every row, which integrates them out. The masked set embedding receives the presence
flag, time, value and censoring status of every cell.

For the one cohort in the example, the two methods agree (posterior mean ± SD). The
exposure is on the logit scale of its two-day window:

| Parameter | True value | NUTS | NPE |
| --- | ---: | ---: | ---: |
| `growth_location` | 2.07 | 2.19 ± 0.09 | 2.23 ± 0.10 |
| `growth_log_scale` | −2.28 | −1.96 ± 0.26 | −1.94 ± 0.27 |
| `exposure` | 1.32 | 0.65 ± 0.46 | 0.52 ± 0.50 |

NUTS kept 1,000 draws from two chains. The worst of the three parameters had a split R-hat
of 1.007 and an effective sample size of 185, and there were no divergences. The example
calls a fit adequate if these three parameters have an R-hat of at most 1.05 and an
effective sample size of at least 100, and the chains have no divergences and no
nonfinite values.

## Calibration

`run_sbc` draws parameters from the prior, simulates a cohort, refits it and records the
rank of the true value. Failed or inadequate fits stay in the count.

| Parameter | NPE: rank test p | 50% intervals | 90% intervals | Contraction |
| --- | ---: | ---: | ---: | ---: |
| `growth_location` | 0.82 | 57% | 92% | 0.46 |
| `growth_log_scale` | 0.71 | 53% | 89% | 0.85 |
| `exposure` | 0.14 | 57% | 95% | 0.46 |

These are 200 replicates, none of which failed. Contraction is the posterior SD divided by
the prior SD, so four hosts say little about how much the growth rates differ. Read it
together with the intervals: an estimator that ignores the data can have correct
intervals and a contraction near 1.

NUTS was repeated only eight times, because each fit takes about half a minute. No fit
failed and nothing was flagged, but eight replicates cannot show calibration. The report
says so with the label `underpowered pass`.

## Run it

```sh
uv sync --dev --extra op --extra numpyro --extra sbi --extra study
uv run --no-sync python examples/within_host_workflow.py OUTPUT_DIRECTORY
```

Use a new directory each time. The sizes can be changed with `--simulations`, `--epochs`,
`--npe-replicates` and `--nuts-replicates`. The directory receives the observed cohort
and the draws (`fits.npz`), one record per SBC replicate, and `report.json`.

Versions: the accepted ranges are the `op`, `numpyro`, `sbi` and `study` extras in
[`pyproject.toml`](https://github.com/ACCIDDA/op_infer/blob/main/pyproject.toml), and the
versions tested, apart from indirect dependencies, are in the `within-host-workflow` job
of the
[CI workflow](https://github.com/ACCIDDA/op_infer/blob/main/.github/workflows/ci.yaml).
The numbers above used op-system 0.14.0, op-engine 0.11.0, NumPyro 0.23.0, JAX 0.12.2, sbi 0.28.0 and
Torch 2.16.0 on a CPU, with the default sizes. The NPE results change slightly with the
number of Torch threads, here four. The run took 21 minutes on a busy computer.

## What this does not show

- Calibration was checked for this model, this sampling plan and this prior only.
- 200 replicates do not detect small errors. In separate checks with 1,000 cohorts and the
  same bank size, 90% intervals of the NPE held the true `growth_log_scale` in 87%. A bank
  of 50,000 rows with a larger network gave 88% and 90% for two training keys.
- SBC checks the average over cohorts. For a single cohort the NPE can still be clearly
  off. In a check on another simulated cohort, its means for two parameters were 1.2 to
  1.3 posterior SDs from those of NUTS and of importance sampling, which agreed with each
  other. Compare the NPE with NUTS for the cohort that matters.
- NUTS has too few replicates for a statement about its calibration.
- The NPE is tied to these sampling days. Another plan needs another training bank.
- Solver error was compared between 32 and 128 steps per interval on 2,000 prior draws:
  the largest difference in log load was 0.002, against measurement noise of 0.69 on
  the same scale. That is an observation on those draws, not a bound.
- One clearance rate is assumed known, and the exposure time is assumed common to all
  hosts. Real data would need both questioned.
