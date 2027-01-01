# Durable native NUTS continuation

`op_infer.adapters.numpyro_resumable` provides a separate, opt-in CPU adapter
for process restart. NumPyro owns initialization, adaptation and every transition.
The adapter requires NumPyro 0.23.0, JAX/JAXlib 0.12.2 and exact checked source
files. It refuses a different runtime, unsupported keys or disabled native host
dispatch. Ordinary fitting and schema1 posterior stores keep their existing APIs.

Define a `ResumableStorePlan` from the intended `PosteriorStorePlan`, replacing
its collection implementation with `numpyro_resumable_reference()`, and supply
`numpyro_state_codec_reference()` and the original warmup count. Model arguments,
target provenance, settings, chain labels, sample layout and checkpoint limits
are bound by that plan. `examples/qualify_numpyro_restart.py` contains a concrete
construction for scalar and correlated Normal controls.

Contextual fragment: supply the model, settings, independently expected plan,
arguments and owned directory before calling the adapter.

```python
from op_infer.adapters.numpyro_resumable import fit_nuts_resumable

# model, settings, plan and root must be supplied by the caller.
result = fit_nuts_resumable(
    model,
    settings=settings,
    plan=plan,
    root=root,
    model_args=args,
    model_kwargs=kwargs,
)
```

An explicit subsequent call with the same plan and directory resumes its verified
committed prefix. There is no automatic retry. The caller decides whether to
restart after reviewing the failure and remaining compute budget.

## Publication and recovery

A verified zero-draw baseline records the complete post-warmup state before the
first retained run. Each positive generation couples a bounded posterior netCDF
shard and a numeric full-state checkpoint in one immutable commit. Recovery
follows these commits; the replaceable head file is a cache. Orphan payloads never
advance progress. An interrupted baseline publication can require repeating the
original warmup; a committed baseline prevents re-adaptation.

Checkpoints use compressed NPZ arrays and an allowlisted tree description, with
typed PRNG keys, exact classes, shapes, dtypes, weak-type flags, adaptation and
original iteration counters. No callable, imported class name, pickle or Python
native object is deserialized. `CheckpointLimits` bounds compressed bytes,
numeric bytes, metadata, leaves, nodes, depth, rank, dimensions and NPY headers.
Read-side file, ZIP and NPY preflight bounds allocation and reconstruction;
producer-side numeric leaf budgets precede host copying. The producer serializes
envelope metadata before enforcing its publication-size limit, so this interface
does not promise a producer JSON allocation bound. The qualified weak-type
conversion is source-pinned; it never converts state through Python numbers.

A new native MCMC instance receives the restored full state and its own original
key. Its original warmup setting remains unchanged. NumPyro may initialize model
callables while preparing that fresh instance; this is separate from adaptation
or a retained transition. The first resumed run includes that setup in its timing.
A fully committed final prefix skips native construction, model calls and
transitions, even if completion publication was interrupted.

The directory requires Linux ext4 and exclusive ownership. Every attempt has an
opened record; ordinary failures retain a failed record. A process killed with
SIGKILL cannot publish a Python failure traceback: an external controller must
retain the acknowledgement, actual signal and termination evidence. This is a
process-crash contract, with no arbitrary power-loss, network-filesystem or
cross-version portability claim.

## Reading and interpretation

`iter_resumable_shards(result.store, expected=plan, root=root)` verifies and reads
one posterior shard at a time. Schema2 records remain distinct from schema1;
existing schema1 readers reject extra continuation fields, including explicit
nulls. Posterior shards use the verified, lossless snapshot helpers.

`ResumableNutsResult` reports complete coverage and recomputed counts from all
committed shards. Timings describe the current attempt. Completion does not
establish posterior adequacy: whole-chain ESS and R-hat remain unassessed.
Bounded posterior/checkpoint buffers do not establish a global JAX RSS bound.

## Finite qualification

`just qualify-numpyro-restart-contracts` requires the exact optional runtime and
runs manufactured codec, corruption, lifetime, publication and continuation
controls with no skipped cases or native sampling transitions. Current and
minimum supported core dependencies also read fixed historical schema1 records.

The separate `examples/numpyro_restart_plan.json` fixes 36 fresh processes:
ordinary and uninterrupted controls, eight independent interruption points and
their eight explicit resumes, for one scalar chain and two sequential dense-mass
correlated chains. Each uses 32 original warmup steps, 13 retained draws and
chunks of four, including the final partial chunk. K6 deliberately omits one
head replacement and invokes production recovery under the same owner; it is
labelled synthetic. Other barriers cover baseline verification/publication,
flushed posterior, verified state, committed generation, final partial generation
and committed completion.

The one-row command requires an external reviewed controller to freeze sources,
verify dependencies, grant each row once, enforce four CPUs/6GiB/zero swap/20min,
acknowledge the durable barrier, send SIGKILL and verify actual termination before
its dependent resume. It never schedules, signals, retries or replaces a worker.
The finite table permits at most 1,056 warmup and 414 retained transitions across
chains, within a conservative total cap of 1,542. Unused allowance permits no
extra attempt. Failed, attempted and unrun rows must remain visible. A source
review or manufactured test pass alone does not qualify that native campaign.


The ordinary comparator deliberately retains its finite native sample buffers;
NumPyro caches can keep its MCMC object reachable after local references are
released. It is outside the bounded collector's native-buffer lifetime contract.
The qualifier records categorized live-reference counts: all posterior-host and
checkpoint copies must be released, and bounded uninterrupted/resumed runs must
also release obsolete native sample buffers before the next run and at completion.
It does not invoke garbage collection, clear global caches or delete arrays.

The first local campaign failed both ordinary controls at a broader, incorrect
final lifetime assertion after completing 96 warmup and 39 retained transitions
across chains. Its other 34 rows were not run. No interruption boundary was
exercised. Those failures remain evidence; a corrected campaign requires a separate
prospective execution amendment and cannot reuse the original one-time grants.
