# Native NumPyro NUTS

The optional `op_infer.adapters.numpyro` module fits native NumPyro models
with NUTS/MCMC and returns a shared `Posterior`.
It wraps NumPyro; it contains no sampler implementation.

```bash
uv sync --dev --extra numpyro
uv run python examples/numpyro_normal.py
```

The [complete example](https://github.com/ACCIDDA/op_infer/blob/main/examples/numpyro_normal.py)
fits a standard Normal location prior to observations `[0.5, 1.5, 1, 2]` with
independent unit-variance Normal measurement noise. Its analytic posterior has mean
`1` and variance `1/5`. The example emits sample moments, raw diagnostics, counts and
provenance identity. It is a deterministic smoke qualification, not powered SBC or
proof of sampler adequacy. It uses no biological model, provider or solver dependency.
The example includes source hashes for its model and the op_infer modules it uses;
dependency versions remain separate.

## Declare the run before fitting

```python
from op_infer.adapters.numpyro import NutsSettings, SiteLayout
from op_infer.rng import RandomKey

settings = NutsSettings(
    key=RandomKey(seed=2026, stream="reference_fit", index=0),
    sites=(SiteLayout(name="theta"),),
    num_warmup=100,
    num_samples=512,
    num_chains=2,
)
settings_payload = settings.manifest_json()  # Exact bytes: UTF-8 encode before storing.
settings_reference = settings.reference
```

`NutsSettings` is immutable and versioned. It validates integer budgets, finite
acceptance controls, RNG identity and complete named event layouts. The resolved
settings reference includes output labels/order, the chain method (sequential by
default), thinning (one by default), retained sites, disabled progress output,
the initialization strategy (`init_to_uniform(radius=2)` by default), whether
model inputs are traced, and
requested sample diagnostics. Remaining native defaults are tied to the exact
NumPyro version.
The default numerical backend must be CPU, with JAX's `enable_x64` flag matching the
recorded setting. The adapter checks globals and does not alter them. This flag
records precision availability; it does not assert that every model array is float64.
Replay is qualified within a fixed CPU/software configuration; cross-device/compiler
bitwise equivalence is not claimed.

Set `collect_warmup=True` to retain adaptation statistics separately in
`result.warmup`, a `WarmupRecord`. The default is false and preserves the existing
settings identity. Warmup divergences are separate from retained-transition
divergences. The initialization/warmup timer includes compilation; the sampling
timer also includes any compilation during that phase. Neither isolates compilation
cost; [`record_compilation`](#many-datasets-of-one-shape) does. Collection preserves the native post-warmup state and RNG continuation.

An optional synchronous `warmup_callback` on `fit_nuts` receives an independent,
initially read-only host copy before retained sampling starts. The callback requires
warmup collection; its `sampling_seconds` is still `None`. A callback failure
propagates and prevents retained sampling. Callers can use the callback to persist
completed warmup before a later interruption. A hard process kill cannot recover
unpublished device-resident retained transitions; callers must record that missing
diagnostic scope explicitly.

Build the existing `Provenance` with `estimator_settings=settings.reference` and
the exact versions from `numpyro_backend_versions()`. Other numerical dependencies
can be retained alongside them. Store the settings payload with its reference; a
hash does not store or authenticate its payload. The helper reads installed versions
without importing the backends. `model_dump_json()` saves the input record;
`manifest_json()` additionally includes the resolved fixed adapter policy and is
the exact content hashed by `reference`. The caller owns prior, model, data/unit, target,
source and numerical identities; the adapter does not infer their scientific truth
from a Python callable or hash arbitrary dynamic model inputs. Use independently
verified source/data manifests when scientific claims require them.

Contextual fragment: Contextual fragment requiring trusted native model, data and fit provenance; the linked complete consumer tests the operation.

```python
from op_infer.adapters.numpyro import fit_nuts

# model is a trusted native NumPyro callable; provenance is constructed as above.
result = fit_nuts(
    model,
    settings=settings,
    provenance=provenance,
    model_args=(observations,),
    model_kwargs={},
)
posterior = result.posterior
```

Inputs are passed to the native model at runtime. They remain caller-owned; this
does not promise cross-backend differentiation or a generic compile-cache policy.
`rng_key`, `init_params` and `extra_fields` are reserved run controls in model kwargs.
Native model source and behavior-changing arguments must match their declared
provenance. The model must supply a deterministic differentiable potential conditional
on its latent state and recorded inputs; uncontrolled randomness is unsupported.
An augmented pseudo-marginal target is refused: the qualified augmented
adapter is not implemented by this interface. Declaring an analytic, deterministic or
frozen-random target never makes ordinary NUTS an exact pseudo-marginal algorithm.

## Chain execution, initialization and compiled model inputs

Three optional settings select native execution; each is part of the settings
payload and digest. Their defaults reproduce the earlier fixed policy and do not
by themselves change the settings digest. Digests still differ from 0.0.3,
because `energy` is now a recorded statistic. A non-default value appears in the
`settings` record and in the resolved `chain_method` or `initialization` entry;
`jit_model_args=True` also adds a top-level entry.

```python
from op_infer.adapters.numpyro import (
    InitialValue,
    NutsSettings,
    SiteLayout,
    ValueInitialization,
)
from op_infer.rng import RandomKey

vectorized = NutsSettings(
    key=RandomKey(seed=2026, stream="reference_fit", index=0),
    sites=(SiteLayout(name="theta"),),
    num_chains=4,
    chain_method="vectorized",
    initialization=ValueInitialization(values=(InitialValue(name="theta", value=0.0),)),
    jit_model_args=True,
)
assert (
    vectorized.reference
    != vectorized.model_copy(update={"chain_method": "sequential"}).reference
)
```

- `chain_method` is `"sequential"` (default), `"vectorized"` or `"parallel"`.
  Vectorized chains run as one batched program on one device. Parallel chains use
  one JAX device per chain. The adapter refuses `"parallel"` unless
  `jax.local_device_count() >= num_chains`; NumPyro would otherwise fall back to
  sequential chains with only a warning. On CPU the caller must create host
  devices before JAX initializes, either by exporting
  `XLA_FLAGS=--xla_force_host_platform_device_count=N` or by calling
  `numpyro.set_host_device_count(N)` first. The adapter never sets either.
- `initialization` is `UniformInitialization(radius=2.0)` (default),
  `MedianInitialization(num_samples=15)` or `ValueInitialization(values=...)`.
  Uniform and median starts use each chain's own key. Declared values are
  constrained-space values for declared sites: a scalar for a site without event
  dimensions, otherwise a flat row-major tuple sized by its coordinates. Before
  fitting, the adapter traces the model once with the supplied inputs and refuses
  values that do not cover exactly the latent sample sites with their native
  shapes. No site falls back to a random start. Every chain then starts at the
  same point, which weakens between-chain R-hat as a check for multimodality.
- `jit_model_args=True` passes NumPyro's option: model inputs are traced as
  arguments of the compiled sampler instead of being embedded as constants. A
  second fit on new data of the same shape can then reuse the compiled program,
  for example through a caller-configured JAX persistent compilation cache. All
  positional and keyword model inputs become traced values, so Python control
  inputs (such as a `bool` that selects a branch) must be part of the model
  source instead. NumPyro does not apply this option to parallel chains, so that
  combination is refused.

Warmup collection, the warmup callback and phase timing work for all three
methods. Warmup statistics keep axes `(chain, warmup transition)`, collection
leaves retained draws unchanged, and both phase timers synchronize on the
native results before stopping.

**Replay compared with sequential chains.** On the analytic Normal fixture
(two chains, same key), with NumPyro 0.23.0/JAX 0.12.2 and NumPyro 0.15.0/JAX
0.4.36 on CPU:

| Setting | Analytic moment checks | Draws and statistics bitwise equal to the default |
| --- | --- | --- |
| `chain_method="parallel"` | pass | yes |
| `chain_method="vectorized"` | pass | no |
| `jit_model_args=True` (sequential) | pass | yes |

Vectorized chains are a distinct estimator setting: the same key gives different,
equally valid draws. Parallel and traced-input draws matched on this fixture only.
Their settings digests still differ from the default, and other models, compilers
or hosts may not replay bitwise. A consumer relying on equality should run its own
value and draw parity check.

The persistent compilation cache check runs in a fresh process. A second
same-shape dataset added no cached program with `jit_model_args=True`. With the
default and JAX 0.12.2 it added one sampling program. JAX 0.4.36 already passes
array constants as program arguments, so the default also added none there.

### Many datasets of one shape

Calibration and recovery studies fit many datasets of one shape. Compilation can take
most of the time of such a fit, and **by default every `fit_nuts` call compiles again**.
To compile once, use two settings together:

1. a persistent JAX compilation cache, which the caller configures at the start of the
   program, before JAX compiles anything;
2. `jit_model_args=True`, so that the data are not part of the compiled program.

`jit_model_args=True` has no effect on the time without the cache: each call builds a new
native sampler, and JAX reuses its programs only through the cache. The cache also serves
later processes, such as the shards of a study.

Contextual fragment: Contextual fragment requiring a trusted native model, same-shape datasets and a function that builds the provenance of each fit; the linked test runs it in a new process.

```python
import jax

from op_infer.adapters.compilation import record_compilation
from op_infer.adapters.numpyro import NutsSettings, SiteLayout, fit_nuts
from op_infer.rng import RandomKey

# Before JAX compiles anything: old versions ignore the directory afterwards.
jax.config.update("jax_compilation_cache_dir", "jax-cache")
# JAX does not store programs that compile in less than one second by default.
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

fits, compilations = [], []
for index, observations in enumerate(datasets):
    settings = NutsSettings(
        key=RandomKey(seed=2026, stream="replicate_fit", index=index),
        sites=(SiteLayout(name="theta"),),
        jit_model_args=True,
    )
    with record_compilation() as compilation:
        fit = fit_nuts(
            model,
            settings=settings,
            provenance=provenance_for(settings),
            model_args=(observations,),
        )
    fits.append(fit)
    compilations.append(compilation)

# From the second dataset on, every program comes from the cache.
new_programs = [item.programs - item.cached_programs for item in compilations]
```

`record_compilation` reports compilation time apart from the rest of the fit. It works
around any JAX code, including the bounded and restartable adapters.

Seconds for the second of three fits of an epidemic model (20 scan steps, two sequential
chains of 30 warmup and 30 retained transitions) on a busy 14-core CPU. The first fit takes
12–17 seconds with JAX 0.12.2 and 9–10 with 0.4.36, with any setting:

| Settings | JAX 0.12.2, NumPyro 0.23.0 | of which compilation | JAX 0.4.36, NumPyro 0.15.0 | of which compilation |
| --- | --- | --- | --- | --- |
| default | 11.4 | 10.1 | 4.5 | 2.6 |
| `jit_model_args=True` | 11.1 | 9.9 | 4.3 | 2.5 |
| cache | 5.1 | 4.1 | 2.5 | 0.3 |
| cache and `jit_model_args=True` | 2.0 | 0.5 | 1.9 | 0.3 |

With both settings, the first fit of a second process took 2.1 seconds instead of 10.5
with JAX 0.12.2, and 3.0 instead of 5.4 with 0.4.36 (vectorized chains). The remaining
time is mostly tracing, which JAX repeats for each fit.

`jit_model_args` stays off by default. It saves nothing without the cache, it makes every
model input a traced value, which fails for inputs that select a Python branch, and
parallel chains do not support it. The adapter does not configure the cache, because that
is a setting of the whole process. Use a directory that only trusted users can write to:
JAX runs the programs stored there. JAX does not limit its size by default
(`jax_compilation_cache_max_size`). Processes can share the directory. If one is stopped
while it writes an entry, JAX warns and compiles that program each time until the entry is
deleted.

### Retained draw memory

Two further optional settings reduce the memory of retained draws. Each is part
of the settings payload and digest; at their defaults they do not
change the digest.
Neither bounds peak memory by a batch of draws: every retained draw is still
held in memory. Streaming draws to disk in batches is not implemented.

```python
from op_infer.adapters.numpyro import NutsSettings, SiteLayout
from op_infer.rng import RandomKey

lean = NutsSettings(
    key=RandomKey(seed=2026, stream="reference_fit", index=0),
    sites=(SiteLayout(name="theta"), SiteLayout(name="trajectory")),
    num_samples=1000,
    thinning=2,
    retain_sites=("theta",),
)
assert lean.manifest_json().count('"excluded_sites":["trajectory"]') == 1
```

- `thinning=k` passes NumPyro's native thinning. `num_samples` still counts
  post-warmup transitions and must be a multiple of `k`; every `k`-th transition
  is retained, so the `draw` coordinate has `num_samples // k` labels starting at
  zero. Sample statistics, `divergences_per_chain` and diagnostics cover retained
  transitions only: a divergence in a thinned-out transition is not counted.
  NumPyro would thin collected warmup statistics in the same way, so
  `collect_warmup=True` requires `thinning=1`; otherwise adaptation divergences
  would be under-counted.
- `retain_sites` names the declared sites to keep, in declaration order. Every
  native site must still be declared. The other sites are removed natively from
  each collected transition (NumPyro's `~z.<site>` extra field), so, for example,
  a large deterministic trajectory is computed during sampling but its draws are
  never materialized. The manifest records `excluded_sites`. Coordinates used only
  by excluded sites are omitted from the posterior. Retained values are unchanged.
  Excluding sites requires NumPyro 0.16 or newer; older releases are refused.

**Replay of reduced settings.** On the analytic Normal fixture (20 warmup
iterations, 16 or 8 transitions), with NumPyro 0.23.0/JAX 0.12.2 on CPU:

| Setting | Draws and statistics bitwise equal to |
| --- | --- |
| `thinning=k` | every `k`-th transition (`[:, k-1::k]`) of the unthinned run |
| `retain_sites` | the retained sites of the run that keeps every site |

This is observed status on that fixture, not a guarantee for other models,
compilers or hosts. A consumer relying on equality should run its own parity
check.

### Exploratory CPU cost

[`examples/numpyro_chain_methods.py`](https://github.com/ACCIDDA/op_infer/blob/main/examples/numpyro_chain_methods.py)
fits the Normal-location model with four chains, 500 warmup and 2,000 retained
transitions per chain. It uses the four fixture observations and 10,000 synthetic
observations. Each run is a fresh process with
`XLA_FLAGS=--xla_force_host_platform_device_count=4` for every method; each worker
first checks the analytic posterior moments. The
[retained record](assets/numpyro-chain-methods-2026-12-25/results.json) has three
repetitions per method and size in alternating order on a shared 14-logical-CPU
Intel Core Ultra 7 265U Linux laptop (load average about 2–5, run at `nice` 10),
Python 3.12, NumPyro 0.23.0 and JAX 0.12.2. It records the source commit, a
clean-tree flag and the script's SHA-256. Medians:

| Observations | Method | Fit wall time, including compilation | Sampling phase | Process peak RSS |
| ---: | --- | ---: | ---: | ---: |
| 4 | sequential | 8.6 s | 3.6 s | 472 MiB |
| 4 | vectorized | 5.0 s | 1.9 s | 390 MiB |
| 4 | parallel | 2.3 s | 1.0 s | 362 MiB |
| 10,000 | sequential | 5.1 s | 1.7 s | 446 MiB |
| 10,000 | vectorized | 3.6 s | 1.2 s | 390 MiB |
| 10,000 | parallel | 1.4 s | 0.6 s | 355 MiB |

These are descriptive measurements of one small model on one busy host, not a
performance guarantee or a method ranking. The two sizes do not show cost
scaling with data size: every method was slower with four observations. Peak
RSS is read from `ru_maxrss` in KiB, which is valid on Linux only, and includes
JAX import and compilation. Parallel chains also hold a thread and buffers per
device, and accounting that charges cores times wall time can still favor fewer cores.

## Complete layouts and retained native outputs

Every returned native sample/deterministic site must have a `SiteLayout`. There is
no implicit dropping, flattening, renaming or coordinate inference. Scalar sites
have no event dimensions. For a vector site, declare its event dimension and supply
an ordered shared `Coordinate`; all event coordinates must be used exactly. Names
must satisfy the shared posterior format's portable ASCII identifier contract.
Native dotted names require a separately scoped explicit mapping; they are refused
by this initial interface. Chain/draw and diagnostic names are reserved dimensions.

The shared posterior contains all retained post-warmup draws as native JAX arrays,
with shape `(chain, draw, *event_dimensions)` and no implicit thinning or site
removal; see [retained draw memory](#retained-draw-memory) for the explicit
options. The same objects remain available in
`result.native.get_samples(group_by_chain=True)`. Sample statistics retain
`accept_prob`, `diverging`, `num_steps`, `potential_energy` and `energy`,
including every transition. NumPyro's `energy` is the total Hamiltonian energy;
`potential_energy` alone cannot support an energy-based BFMI diagnostic. The
optional warmup record retains the same fields separately. Retention does not
calculate BFMI or establish sampler adequacy. The original native MCMC object
remains available for advanced inspection.
Native arrays retain their mutability; immutable metadata is not an integrity digest.

## Diagnostics and failures

`result.diagnostics` retains native NumPyro effective sample size and **classic split
R-hat** per site/event element. These are not rank-normalized R-hat or bulk/tail ESS.
The adapter explicitly computes these diagnostics on host views; it leaves posterior
arrays native. A single original chain has `split_r_hat=None`, even though splitting
one chain could give a within-chain comparison. Constant or otherwise undefined
diagnostics retain their nonfinite entries. No site disappears from the denominator.

For rank-normalized R-hat and absolute bulk/tail ESS on selected reported quantities,
install the `diagnostics` extra and use
[`adapters.arviz.diagnose_mcmc`](mcmc-diagnostics.md). Pass `to_numpy=np.asarray`
for an explicit JAX host transfer. The separate report retains unavailable elements,
original coordinates, dependency versions and source/input identities. It leaves
the native posterior and these classic diagnostics unchanged.

`divergences_per_chain` counts every divergent retained transition; `nonfinite_values`
counts scalar entries across all returned sites, including deterministic quantities.
This is a value count, not a count of unique failed replicates. Raw arrays and native
transition statistics remain available to independently reconstruct the counts.

`adequacy_status` is always `not_assessed`. The adapter does not convert finite
diagnostics or zero divergences into a calibrated gate pass. Prespecified
thresholds, coverage and readable/passed policies remain
separate from these raw diagnostics. A native initialization/execution failure
propagates as a failed attempt; the adapter invents neither samples nor a successful
posterior. The orchestration layer must retain that failure in its planned denominator.

## Qualification and remaining scope

After installing the extra, `just qualify-numpyro` requires real JAX/NumPyro imports,
strict typing and the complete metadata/native-fit tests. CPU CI runs current Python
endpoints and an independently pinned minimum NumPyro/JAX environment. Tests check
analytic moments, actual native replay, identity/layout guards, named vector outputs,
single-chain/constant-site diagnostic limits and surfaced invalid initialization.
They also check each chain method and initialization against the analytic moments,
and run parallel chains and compiled-program reuse in fresh processes.
`just example-numpyro` executes the complete documented example.

SVI and further native bindings remain planned. Predictive artifacts,
coordinate/stage/context semantics and optional structural/study reporting remain
planned. Per-unit likelihood export is absent from this adapter; use the
[separate SBC runner](sbc-runner.md) to schedule calibration fits. Backend-neutral
parameter/prior/observation catalogs, GPU chains, custom mass blocks and general
`LogDensity` adaptation remain planned.

The wrapper follows [NumPyro's MCMC API](https://num.pyro.ai/en/stable/mcmc.html) and
[native diagnostic definitions](https://num.pyro.ai/en/stable/diagnostics.html).
