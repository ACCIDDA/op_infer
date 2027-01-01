# Shared priors and statistical observations

`JointPrior` declares ordered, named independent coordinates. Each coordinate is
scalar or a fixed-shaped iid event. The initial families are `Normal(loc, scale)`,
`LogNormal(loc, scale)` on log coordinates, `Uniform(low, high)`,
`Gamma(concentration, rate)` and `Beta(concentration1, concentration0)`. Positive
scales/shapes/rates, finite parameters, unique names and event layouts are checked
before sampling. Frozen declarations serialize to versioned content references;
changing order, shape or family changes the prior identity.

```python
import numpy as np
from op_infer.priors import JointPrior, LogNormal, PriorParameter
from op_infer.rng import RandomKey

prior = JointPrior(
    parameters=(
        PriorParameter(name="rate", distribution=LogNormal(loc=-0.5, scale=0.3)),
    )
)
parameters = prior.sample(RandomKey(seed=2026, stream="parameters"), sample_shape=(16,))
assert prior.log_prob(parameters).shape == (16,)
```

The NumPy sampler delegates to SciPy with fresh local generators addressed by
parameter name. Adding/reordering another parameter preserves a name's draws;
changing its shape, parameters or dependency versions need not. There is no
implicit rejection, retry or truncation. Proper bounded priors remain explicit
probability laws, rather than unrecorded filters on a training bank.

`numpyro_sites()` and `torch_sites(dtype=..., device=...)` return native named
laws, with declared coordinate shapes marked as event axes. Native libraries own
fitting and sampling. `log_prob` supplies shared support-aware scoring on native
NumPy, JAX or Torch arrays, summing event axes while retaining matching batch
axes and gradients. Uniform scoring uses `low <= x < high`. Raw native laws can
have different validation/endpoint conventions; use the shared scorer when those
conventions matter. In particular, native NumPyro validation is not a substitute
for support checks on arbitrary evaluation points.

The optional JAX scorer requires NumPyro. All native factories are lazy imports.
`torch_normal_vector()` lowers scalar Normal coordinates in their declared order
to the full-real vector law expected by the existing sbi adapter. Other supports
are refused by that convenience: there is no automatic Jacobian, coordinate
change or altered training prior. [Bounded non-centred Normal/log-normal hierarchies](hierarchical-priors.md)
provide a separate latent-coordinate interface. Arbitrary correlated priors,
fixed-coordinate and general transform catalogs remain planned.

## Observation parameterizations

`IIDObservation` uses the same model for `sample` and per-cell `log_prob`:

| Family | Meaning of affine latent value `offset + slope * latent` | Other parameters |
| --- | --- | --- |
| `normal` | Physical mean | `scale` is standard deviation |
| `lognormal` | Log-location | `scale` is log-standard deviation |
| `poisson` | Nonnegative mean | Variance equals mean |
| `nb2` | Nonnegative mean `mu` | Positive `concentration=k`; variance `mu + mu**2/k` |
| `binomial` | Probability | Integer `trials` |
| `beta_binomial` | Probability strictly between zero and one | Integer `trials`; positive concentration; shapes `p*k`, `(1-p)*k` |
| `bernoulli` | True-positive probability | Positive-test probability `(1-specificity) + (sensitivity+specificity-1)*p` |

Bernoulli/binomial endpoints and NB2 zero mean receive their exact degenerate
probabilities, avoiding finite clamped-logit values for impossible events.
Count support excludes fractional and negative observations. Invalid latent
parameters score as impossible; native sampling may fail on invalid inputs.
Keep failures visible instead of dropping attempts. Returned counts use the
latent floating dtype; choose precision appropriate to the count range.

`mask=True` means observed. Masks must be native boolean arrays with the broadcast
observation shape. Missing values are replaced before density evaluation and
contribute zero; observed zeros remain observations. No reduction across units
or batches is implicit. Statistical missingness assumptions remain caller-owned.

Normal observations optionally declare `lower_limit` and/or `upper_limit`.
Sampling clips to those limits. Scoring a limit uses the corresponding tail
probability, while interior values use density and values beyond a limit are
impossible. This is a censored probability law, not a truncated/rejection-sampled
Normal. Stable native log-CDF kernels retain tail derivatives. Stationary Normal [AR(1) dependence](ar1-observations.md) is qualified.
Non-Normal censoring remains planned; unsupported censoring declarations fail
rather than silently switching likelihood.

For Normal measurements, `log_prob(..., scale=sd)` accepts a native,
broadcastable and traceable standard deviation that overrides the static
`scale` field, so a sampled measurement-error SD can be scored inside a NumPyro
model. Selected cells with a nonpositive or nonfinite override score as
impossible. Omitting it leaves values and the content reference unchanged; the
reference records only the static field.

```python
from op_infer.observe import IIDObservation

sensor = IIDObservation(family="normal", scale=0.2, lower_limit=0.0)
latent = np.array([0.4, 0.8])
measurements = sensor.sample(latent, RandomKey(seed=2026, stream="sensor"))
terms = sensor.log_prob(latent, measurements, mask=np.array([True, True]))
assert terms.shape == latent.shape
```

### Quantized Normal measurements

`BinnedNormalObservation` records which interval contains an underlying Normal
measurement. Declare at least one finite, strictly increasing `cutpoints` tuple.
For `K` cutpoints, the observation is a zero-based code in `0, ..., K`:
`0` means `(-inf, c[0])`, an interior code `j` means `[c[j-1], c[j])`,
and `K` means `[c[K-1], inf)`. An exact boundary draw belongs to the higher bin.
Codes label intervals; they are neither physical measurements nor midpoints.
The affine mean and standard deviation have the same meanings as in the
continuous Normal law. Cutpoints use those measurement coordinates, so callers
must explicitly transform an instrument's reporting scale when necessary.

Sampling draws through the existing Normal implementation and records the bin.
Scoring returns the Normal probability of that same interval, with open-ended
limits receiving tail probability. Finite intervals use native log-CDF kernels
and stable log differences, reflecting right-tail intervals to avoid subtracting
probabilities rounded to one. Tests compare extreme and narrow intervals with
independent scaled quadrature and latent gradients with truncated-Normal moments.
For intervals crossing the mean, lower tails below -40 standard deviations have
unrepresentable float64 mass and are excluded before native differentiation;
this prevents an inactive tail from contaminating a saturated bin's gradient.
NumPy, JAX and Torch CPU float32/64 values and sampling are qualified; float64
gradient and JAX JIT/vmap checks cover the declared scope. This new law has not
been separately qualified on CUDA. Precision must resolve cutpoints, their
standardized separation and the log-CDF difference; very narrow intervals can
lose relative accuracy, and differences that round to zero have zero computed
probability. Use sufficient precision for the declared instrument partition.

```python
from op_infer.observe import BinnedNormalObservation

quantized = BinnedNormalObservation(cutpoints=(-0.5, 0.25, 1.0), scale=0.2)
codes = quantized.sample(latent, RandomKey(seed=2026, stream="quantized-sensor"))
log_mass = quantized.log_prob(latent, codes)
assert np.isfinite(log_mass).all()
```

Integer or real floating arrays may hold codes; samples retain the latent
floating dtype. Fractional, negative, nonfinite or out-of-range codes score as
impossible. Missing masks follow the existing native boolean convention and
allow missing NaNs to contribute zero. The content reference records the entire
partition, boundary convention, affine parameters and noise scale. A partition
is fixed for the whole observation channel; distinct instruments can use distinct
named channels. Arbitrary per-cell interval bounds, mixed exact and interval
reports, correlated errors and a dedicated curvature API remain outside this
interface. The implementation partially addresses
[observation issue #6](https://github.com/ACCIDDA/op_infer/issues/6).

### Per-observation censoring with explicit status

`CensoredNormalObservation` scores a channel whose cells mix quantified readings
with reports below or above limits that vary by cell (assay, site or batch).
Each cell carries an integer `status`: `0` exact (density at `observed`), `-1`
left-censored below `lower_limit`, `1` right-censored above `upper_limit` and `2`
interval-censored between both limits. Censoring follows `status` only. A
quantified value equal to its limit stays an exact density, and `observed` is
ignored in censored cells. Status, limits, an optional traced `scale` and the
mask are native arrays broadcast with the observations. Status and both limit
arrays are passed together, so a censored code never meets a silently absent
limit; use infinite (or NaN) limits in cells that do not need them. Infinite
limits are allowed; empty intervals and unknown codes are impossible, NaN in
an exact value or used limit gives NaN, and masked or unused NaNs contribute
zero value and zero gradient.

```python
from op_infer.observe import CensoredNormalObservation

assay = CensoredNormalObservation(scale=0.3)
limits = np.array([0.5, 0.7])
readings = assay.sample(latent, RandomKey(seed=2026, stream="assay"))
reported, status = assay.censor(readings, lower_limit=limits)
log_terms = assay.log_prob(
    latent,
    reported,
    status=status,
    lower_limit=limits,
    upper_limit=np.full(2, np.inf),
)
assert np.isfinite(log_terms).all()
```

`sample` draws uncensored readings with the `IIDObservation` Normal sampler;
`censor` reports them against per-cell limits, returning the clipped values and
`int32` status codes `-1`, `0` or `1`. Interval codes describe reporting rules
(for example detected but below quantification) and are supplied by the caller.
`censor` refuses limits with `lower_limit >= upper_limit` in any cell whenever
the limits are concrete. Tails use native `log_ndtr`; finite intervals use the
reflected, stable log difference shared with `BinnedNormalObservation`. Very
narrow intervals lose relative accuracy through cancellation (about `1e-8` for
a width of `1e-9` standard deviations in float64), and intervals that collapse
in the working precision score `-inf`. Tests compare NumPy, JAX and Torch with
SciPy `logpdf`, `logcdf` and `logsf` on a grid including far tails and an exact
value at its limit, latent and scale gradients with finite differences, JAX
JIT/vmap and a NumPyro factor with a sampled scale, and an exact grid posterior
whose PIT values are uniform when about half the reports are censored.

Relation to the other Normal laws: `IIDObservation` clipping is the special
case of one fixed limit per side, identifying censoring by equality with the
limit; its values and reference are unchanged. `BinnedNormalObservation` scores
codes on one shared partition. Here limits vary by cell and exact readings mix
with censored reports. The content reference (kind
`censored-normal-observation-v1`) records the status codes, affine map and
static scale; per-cell limits and status are data supplied at scoring time.
Correlated errors and non-Normal censoring remain outside this law. CUDA has not
been separately qualified for it.

Score the law directly, for example inside a NumPyro `factor`, or as a
`StatisticalModel` channel. Through a channel, status and both limits are
required for every cell (see [per-cell channel data](#per-cell-channel-data)),
so a censored report is never scored as exact by omission.

Run the independent quantized-sensor frequency example with
`uv run python examples/quantized_sensor.py`. This is the fixed-cutpoint Normal
interval law also used by
[PyMC OrderedProbit](https://www.pymc.io/projects/docs/en/stable/api/distributions/generated/pymc.OrderedProbit.html)
and [Stan ordered probit](https://mc-stan.org/docs/functions-reference/bounded_discrete_distributions.html#ordered-probit-distribution),
after adjusting for their respective scale and code conventions.
Tail evaluation uses the native equivalent of
[SciPy log_ndtr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_ndtr.html).

NumPy uses SciPy laws, JAX uses NumPyro and native JAX keys, and Torch uses local
CPU or device-matched CUDA generators. Gamma-Poisson/beta-binomial Torch draws use Torch's native Gamma
primitive with an explicit generator; that private primitive is covered at the
required Torch dependency floor and current version. No global RNG state is
seeded or consumed. JAX keys can be dynamic inputs to jitted/vmapped sampling;
`RandomKey` lowering is host setup. Cross-backend bitwise draw equality is not a
promise. Beta-binomial scoring uses native log-gamma identities on JAX/Torch:
the qualified JAX beta-log implementation showed about 1e-6 error on a small
float64 reference, so scoring does not use that approximation.

### Readings with outliers

`CensoredStudentTObservation(df=..., scale=...)` has heavier tails than the Normal law, so
single outliers move the fit less. Its status codes, limits, masks, cell data and `censor`
are those of `CensoredNormalObservation`, and both can be used in the same places.

- `scale` is not the standard deviation. That is `scale * sqrt(df / (df - 2))` for `df`
  above 2, and infinite otherwise.
- `df` is a fixed setting between 0.1 and 1e6. It cannot be a sampled parameter.
- Torch has no Student-t distribution function, and the usual ones give a probability of
  zero in far tails. This law therefore uses one formula with a 48-point quadrature in
  NumPy, JAX and Torch. In float64, log tails agree with 30-digit references to 2e-11 for
  `df=0.1` and to about 1e-14 for `df` of 0.5 or more; in float32 the relative error is
  about 3e-7.
- With a status array, every cell uses this quadrature, also an exact one. Memory per cell
  is then about 250 numbers for a score, 1,200 for a gradient and 2,500 for a
  Hessian-vector product, so a gradient for a million float64 cells needs about 10 GB.
  Calls without a status array do not need it.
- A reading or limit whose standardized value is beyond the largest number of the dtype is
  scored at that number. For `df` near 0.1, about 1 in 10,000 float32 draws is beyond it
  and becomes infinite.
- Very narrow intervals lose relative accuracy, as for the Normal law.
- CUDA has not been qualified for this law.

### Counts of several categories

`MultinomialObservation` scores vectors of counts that share one total, such as a
differential cell count. Separate binomial laws would ignore that the counts add up.

```python
from op_infer.observe import MultinomialObservation

shares = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
cells = MultinomialObservation(concentration=40.0)
counts = cells.sample(
    np.log(shares),
    RandomKey(seed=2026, stream="cells"),
    totals=np.array([200, 180]),
)
log_terms = cells.log_prob(np.log(shares), counts)
assert log_terms.shape == (2,)
```

- The last axis holds the categories. The latent value holds logits or log-probabilities.
  If the forward model returns abundances, pass their logarithm: the law normalizes it.
- There is one factor for each vector, so the result has no category axis. A mask has the
  shape of the result.
- A vector with some categories missing is not supported. NaN in a selected vector gives
  NaN. Mask the whole vector, or add up categories that were not counted separately.
- `concentration` adds variation between samples beyond counting: each variance is that of
  the multinomial law times `(total + k) / (1 + k)`. `log_prob` also takes it as a traced
  array, for example as a sampled parameter. This is not available through a channel.
- Without `trials`, the law is conditional on the total of each vector. Sampling then needs
  `totals`. `StatisticalModel.simulate` has no such argument and needs `trials`.
- A count in a category with probability zero (a logit of minus infinity) is impossible. A
  vector without any counts scores 0.
- For large concentrations the law approaches the multinomial law, without additional
  error.
- The absolute error of a score grows with the total: to about 1e-5 times the total in
  float32 and 1e-14 times in float64. With float32, which is the default in JAX, a total
  of 3,000 gives an error of up to 0.02, and a total of a million gives steps of about 1
  that disturb MCMC. Use float64 for totals of more than a few thousand. With a
  concentration, the error of gradients grows with the total too, but it is much smaller:
  in float32 up to about 1e-3 for a total of 3,000 and 0.2 for a million.
- CUDA has not been qualified for this law.

## Compose with an identified forward

`StatisticalModel` binds the existing `ForwardModel`, `JointPrior` and named
`ObservationChannel`s. Construction checks prior identity/order against forward
provenance and checks channel-to-latent bindings. `simulate` takes explicit native
parameters; `sample_numpy` separately draws NumPy parameters on the parameter
stream. Each channel receives independent, name-addressed observation noise.
`SimulationResult` keeps parameters, latent outputs, measurements, stream
addresses and the complete pipeline reference separate.

`log_prob` evaluates those same observation objects and returns named per-cell
terms (one per vector for count vectors), with explicit optional masks and per-cell channel data. The pipeline identity includes observation
laws, channel bindings, prior and complete forward provenance. It does not
silently replace a saved bank's prior/target or upgrade old artifacts. Keep the
pipeline reference in the caller's immutable artifact manifest and supply its
expected identity independently on reuse. Borrowed arrays remain mutable native
objects until an explicit snapshot boundary.

### Per-cell channel data

A law scored from per-cell arrays besides the observations and mask declares
them: `required_cell_data` and `optional_cell_data` map `log_prob` keyword
names to dtype kinds (`"integral"` or `"real floating"`). For
`CensoredNormalObservation`, `status`, `lower_limit` and `upper_limit` are
required and a traced `scale` is optional. `log_prob(cell_data=...)` takes one
mapping per declaring channel:

Contextual fragment: Contextual fragment requiring a StatisticalModel with a censored assay channel, its parameters, design, key and reported status and limits; the linked complete consumer tests the operation.

```python
assay_channel = ObservationChannel("assay", "signal", CensoredNormalObservation())
terms = model.log_prob(
    parameters,
    design,
    key,
    {"sensor": sensor_values, "assay": reported},
    cell_data={"assay": {"status": status, "lower_limit": lower, "upper_limit": upper}},
)
```

Before scoring, every required name must be present (a missing subset, or all
of them, is refused), unknown names and channels without declarations are
refused, and each array must be native to the latent namespace, have the
declared dtype kind and exactly the broadcast shape of the channel's latent
output and observations. Arrays that would merely broadcast are refused, so
limits recorded for another selection cannot silently align. Routed values
equal direct `log_prob` calls per cell on NumPy, JAX and Torch, including
JAX `jit` and native gradients with a traced scale broadcast to the cell shape.
A `scale` passed through `cell_data` is outside the `JointPrior`, the forward
parameters and the pipeline identity (which records only that an override is
accepted); placing a prior on it and inferring it is the caller's
responsibility.

The pipeline reference records each channel's declaration, not the data
bytes; data provenance stays with the caller's artifact manifest. Channels
without declarations keep their earlier identity bytes. `simulate` (and
`sample_numpy`) refuse a model with a channel declaring any cell data: reports
such as censoring status are not generated from latent draws, and a routed
scale could make scoring differ from the static sampling law. Sample the law
and apply `censor` with explicit limits instead.

This composition works with callable or qualified compiled forwards. No second
ODE, sampler or trade-study runner is introduced. Optional CPU qualification
covers independent distribution references, support, moments, event/batch shapes,
JAX JIT/vmap, native gradients, channel streams and the analytic decay pipeline:

```shell
uv sync --dev --extra numpyro
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6'
just qualify-statistics
```

The [separate A100 qualification](cuda-qualification.md) covers scoped JAX/Torch
CUDA densities, sampling and gradients at float32/64. CuPy statistical lowering
remains explicitly unsupported. [CPU pipeline timing and memory](pipeline-performance.md)
and application performance have separate evidence requirements.

References: [SciPy distributions](https://docs.scipy.org/doc/scipy/reference/stats.html),
[NumPyro distributions](https://num.pyro.ai/en/latest/distributions.html),
[PyTorch distributions](https://docs.pytorch.org/docs/stable/distributions.html).

See [Normal censoring scores and curvature](censoring-curvature.md) for the
native differentiation contract and independent moment references.
