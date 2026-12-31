# Bounded native NUTS collection

The active consumers are bounded posterior collection (#140) and verified
artifact availability (#8). `fit_nuts_to_store` wraps native NumPyro initialization,
adaptation, NUTS transitions and continuation. Its result holds a completed
`StoreReference`, per-chain divergence counts, nonfinite element counts and phase
timings. Both `diagnostics` and `adequacy_status` are `"not_assessed"`.

Install the `numpyro` and `arviz` extras. This opt-in mode requires **NumPyro 0.23.0,
JAX/JAXlib 0.12.2, CPU float64, sequential chains, thinning one and uncollected
warmup**. It checks exact native source identities because bounded release uses
private sample-backing fields. Changed versions or sources are refused. Ordinary
`fit_nuts` keeps its existing dependency floors and result contract.

## Prepare an independently expected store

Construct ordinary `NutsSettings` and matching `Provenance` first. Construct a
`PosteriorStorePlan` using that provenance, chain labels `range(num_chains)`,
`DrawRange(start=0, stop=num_samples)`, and the exact retained site/event layouts.
Bind fixed explicit inputs with `numpyro_model_arguments_reference(args, kwargs)`.
Bind `CollectionPolicy.implementation` with `numpyro_collection_reference()` and
choose a positive chunk size. Record every retained site and these native
statistics, in ordinary adapter order:

| Statistic | Required NumPy dtype |
| --- | --- |
| accept_prob | `<f8` |
| diverging | `\|b1` |
| num_steps | `<i8` |
| potential_energy | `<f8` |
| energy | `<f8` |

The collector checks known statistic dtypes, settings, backend versions, chains,
planned counts, retention layout and input identity before model work. The store
must satisfy the [verified local store](posterior-shards.md) contract, including
Linux ext4, exclusive ownership and the explicit required availability closure.
A committed prefix is refused: durable native-state restart has a separate
qualification and is unavailable here.

Contextual fragment: the trusted model, settings, independently constructed plan,
explicit inputs and output directory must be supplied before calling the
synchronous entry point:

```python
result = fit_nuts_to_store(
    model,
    settings=settings,
    plan=plan,
    root=output_root,
    model_args=args,
    model_kwargs=kwargs,
)
```

Use [the finite native control](https://github.com/ACCIDDA/op_infer/blob/main/examples/qualify_numpyro_store.py)
for a complete example of plan construction. Input arguments accept exact NumPy
arrays or CPU JAX arrays, immutable Python scalars/strings/None, and ordered
recursive tuples/lists/string-key dictionaries. Array kind, dtype, shape and
lossless contents enter the argument reference; dictionary order is retained.
Python floats are bound by their IEEE binary64 bytes, including NaN payload
and sign bits.
The adapter owns detached, read-only host copies for the run. NumPy scalar
objects, ndarray subclasses (including masked arrays), object/complex arrays,
cyclic containers and implicit device transfers are refused. These checks do not
inspect a trusted callable's closure or establish scientific provenance; pass
fixed data explicitly and retain its original payload.

## Native host dispatch

The default `dispatch="compiled"` uses the original compiled collection policy.
To select NumPyro's own host collection branch, independently plan the store with
`numpyro_host_collection_reference()` and pass `dispatch="native_host"` to the
same entry point. A compiled-mode plan cannot select host dispatch or conversely.
The host collection reference records this dispatch override separately from the
ordinary `NutsSettings` manifest, whose native progress default remains false.
Native initialization, adaptation, sequential chain ordering, original key
splitting, full states and publication/release rules stay the same.

Host dispatch requests `MCMC(progress_bar=True)` and verifies the effective flag
before any ValueInitialization trace or model call. Pinned NumPyro forces that
flag false when `CI` or `PYTEST_XDIST_WORKER` is present, including empty or `"0"`
values. Such calls fail closed. The library never edits environment variables,
forces native fields back on, patches NumPyro or silently falls back to compiled
collection. A caller wanting quiet host dispatch can set `TQDM_DISABLE=1` before
importing tqdm. This controls presentation; it is not a sampler setting.

The native single-chain host collection branch also applies within NumPyro's
sequential multi-chain mapping. The same single MCMC object and native chain/key
mapping are retained. The profile addresses repeated collection dispatch;
visible buffer limits remain distinct from total JAX/compiler/allocator memory.
No constant RSS, general speedup or adequacy claim follows from choosing it.

## Collection, failures and reading

The initial native object requests one chunk, including its unused uncollected
warmup buffers. After synchronization those sample references are released. Each
retained run carries the full native state and its RNG, without resetting the
transition counter or repeating adaptation. Complete chain batches are copied to
host, losslessly written and read back, then committed. Only the two guarded
native sample references are cleared; sampler state and callable/init caches
remain intact. The final partial chunk is retained. The final batch is released
before completion re-verifies the store.

A phase failure propagates and preserves the prior committed prefix and failure
evidence. There is no automatic retry. Nonfinite retained values/statistics are
preserved losslessly and counted; they do not establish adequacy. Divergence
counts cover retained transitions only. Uncollected warmup supplies no complete
warmup divergence history. Timings distinguish synchronized initialization/
compilation/warmup, retained sampling, host copies, and publication/readback/
completion verification; they do not isolate compiler time.

Read one shard at a time with
`iter_posterior_shards(result.store, expected=plan, root=output_root)`.
Exhaustion verifies complete planned coverage. Early closure gives partial
inspection. No full posterior, native MCMC object, concatenation, ESS or R-hat is
returned. A separate diagnostic pass needs its own resource budget and adequacy
policy; streaming results cannot satisfy an SBC adequacy gate by themselves.

## Finite engineering qualification

`just qualify-numpyro-store-contracts` requires the exact opt-in runtime and
executes fake-only ownership, availability, preflight, lifetime, adverse-value and
phase-failure controls, with no native transitions. Missing packages or a skipped
selected control fail qualification.

The separate command
`python examples/qualify_numpyro_store.py NEW_OUTPUT_DIRECTORY` fixes sixteen
native execution routes: scalar/correlated Normal targets with one/two chains,
32 warmup and 13 retained transitions, chunk size four, plus median/value
initialization and excluded-latent/derived-site controls with 16 warmup and eight
retained transitions. Each principal case compares ordinary seeded execution,
bounded collection and an unconditional one-shot continuation from the common
post-warmup state. All draw/statistic arrays, full native state trees and typed
RNG implementation/words are compared and retained losslessly. Warmup's internal
native `run` is recorded separately from retained chunks. Weak references and
fixed-input sampler/cache identity checks refuse prior-batch retention or cache
growth; regular/final collection shapes are bounded to two.

Run that command only in an explicitly budgeted, fresh four-CPU, 6 GiB, 20-minute
worker on ext4. Keep all six case records and the sixteen-route denominator,
including failures; never change seeds or tolerances after results. The command
is finite software qualification, with no posterior adequacy or calibration
claim. A separate fixed memory experiment is required for timing/RSS evidence.
Bounded visible sample arrays alone do not imply a global JAX/XLA memory bound,
constant process RSS or a speedup. Durable restart remains separately qualified.

The memory command `python -m examples.benchmark_numpyro_store NEW_DIRECTORY ID`
selects one fixed registry ID from 0 to 13. IDs 0–11 cross retained counts
512/4096, chunk sizes 32/128 and seeds 14/71/113. IDs 12–13 are **one full batch
through the same collector**, at totals 512/4096 and seed 14. All use two
sequential chains and 256 warmup transitions. These controls isolate batch size
within the same collection/publication pipeline; they are not performance
measurements of ordinary `fit_nuts`. Ordinary-fit sequence parity remains
mandatory in the separate sixteen-route correctness command.

Run each ID in a fresh four-CPU, 6 GiB, 20-minute ext4 worker, at most two workers
concurrently, with disjoint four-CPU affinities. Retain the full fourteen-worker
denominator. Compare matching totals/seeds across fixed chunks; seed 14 also has
the full-batch controls. Fixed-chunk visible-buffer acceptance applies to the
twelve bounded workers; full-batch buffers intentionally scale with the total.
The observer checks exact element/byte counts and lifetimes, records process RSS,
actual observed thread counts, kernel cgroup memory counters, and bounded native
cache identities. Timings include observer inspection and state serialization;
keep this overhead explicit. Named numerical thread-pool environment controls
set to one do not imply an internal XLA/compiler pool of one thread. Measured
RSS/time and this small target alone establish no speedup or global memory bound.


The opt-in host correctness command adds `--dispatch native_host` to the same
six-case, sixteen-route command in a new worker and evidence directory. Its
caller must establish an explicit environment without native CI/xdist overrides.
Compiler phase markers distinguish ordinary/common compiled routes from bounded
host warmup and each retained chunk. Numerical comparisons require matching
dtype, shape and raw bytes. Nonfatal parity findings do not suppress the
unconditional common-state control; fatal host errors retain later cases as
not run. Keep all planned routes in the denominator.

For the separate host memory experiment, the benchmark command accepts
`--dispatch native_host` only with IDs 0, 3, 6 and 9: the original correlated
Normal target, two sequential chains, diagonal mass, seed 14, counts 512/4096
and chunks 32/128. Budget these four fresh workers explicitly, at most one
concurrent. Compare against accurately labeled retained compiled controls only
after verifying identical target/arguments/settings/native sources; do not
relabel the old source or infer a timing speedup across different campaigns.
