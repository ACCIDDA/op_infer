# Verified posterior shards

Use `op_infer.adapters.posterior_store` to publish and read bounded host snapshots
with an independently expected plan. This implements the posterior-shard slice
of [artifact availability #8](https://github.com/ACCIDDA/op_infer/issues/8) and
supports the bounded-collection consumer in
[#140](https://github.com/ACCIDDA/op_infer/issues/140).
Native samplers and durable sampler restart have separate qualification scopes.

`PosteriorStorePlan` records the complete existing provenance, fixed model-argument
reference, exact member/event labels and their scalar types, ordered variables
and storage dtypes, and a half-open draw range. It stores a range descriptor,
not every planned draw label. `CollectionPolicy` records the chunk size,
implementation, retained final partial chunk and independent maximum shard-file
size (64 MiB by default). Metadata records have a fixed one-MiB limit. All ranges
are per original member; chain and training-seed axes retain their meaning.
Initial stores require unit thinning and stride.

The writer is an exclusive context manager. `append` accepts a complete host
`Posterior` for the next exact chunk. Explicitly transfer/detach native arrays
before this boundary. The existing lossless compressed `write_netcdf` and guarded
`load_netcdf` preserve numeric values, precision and nonfinite/adverse entries.
Independent shape/layout and file-size guards precede eager candidate loading.
Numeric draws, trajectories and statistics never enter JSON.

The store publishes immutable payloads and numbered predecessor-linked commits,
then advances a small atomic head pointer. Commits are authoritative: reopening
verifies a contiguous prefix and repairs a stale/missing head. A head ahead of
missing/corrupt commits, a gap with stranded later commits, duplicate generation,
changed source/target/runtime/policy or conflicting completion is refused.
Pending/orphan payloads and immutable failed-attempt events remain failure
evidence. A failed append poisons that attempt; close it and verify recovery
before deciding how to proceed. Reopening storage does not restart a sampler.

`complete` rechecks exact planned coverage and returns a `StoreReference`.
Retain that reference and the expected plan independently outside the store.
`iter_posterior_shards(reference, expected=plan, root=...)` first anchors the
metadata chain to that completion, then verifies and yields one detached shard
at a time. Exhaustion checks every numeric payload; stopping early is partial
inspection. It never concatenates samples or computes whole-chain ESS/R-hat.
Retaining yielded arrays or materializing a complete posterior is the caller's
separate resource decision.

`required_artifacts` declares the availability closure explicitly. Only those
local paths must resolve to the independently expected kinds, lengths and exact
byte hashes. Other descriptive provenance references do not silently become
required files. Resolution refuses absolute/ambiguous paths, root escapes,
symlinks and payload hardlinks; there is no URL fetcher. Hash verification checks
integrity against caller expectations; it does not authenticate those expectations.

The initial publication scope is cooperative owners on **Linux ext4**, using
`flock`, exclusive hard links and strict file/directory fsync. Root, nested store
directories and referenced store files are qualified separately. An interrupted
metadata publication may leave exactly one matching internal `.pending-<uuid>`
hardlink beside its published name; that verified pair remains readable and is
preserved. Other hardlinks are refused. These exception-injection controls do not
establish arbitrary network-filesystem or physical power-loss behavior.

Run the complete public engineering fixture into a new retained directory:

```bash
uv sync --dev --extra arviz
just qualify-posterior-store
uv run --no-sync python examples/posterior_shards.py /absolute/new/output
```

It publishes five manufactured values per chain in three shards, keeps the plan
and completion identity outside the store, then checks every streamed value.
Expected counts are two members, five draws per member and three shards. The
fixture runs no sampler and makes no statistical adequacy or performance claim.
