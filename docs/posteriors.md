# Posterior containers and snapshots

`op_infer.posterior.Posterior` stores supplied
draws, sample statistics and optional per-unit log likelihoods with the existing
`Provenance` record. It does not run inference, qualify sampler adequacy, merge
shards or produce predictive reports.

## Native arrays and explicit coordinates

Every variable starts with two sample axes: `chain, draw` or `seed, draw`.
Training seeds remain seeds, not interchangeable MCMC chains. All variables use
the same member/draw coordinates and one native array backend. Event dimensions
follow those axes. Coordinates are required explicitly, are ordered and unique,
and cannot be silently sorted, aligned, flattened or broadcast.

Contextual fragment: Contextual fragment requiring complete independently constructed provenance; the linked complete consumer tests the operation.

```python
import numpy as np
from op_infer.posterior import Coordinate, Posterior, SampledVariable

# Construct the existing complete Provenance record independently; see
# design/numerical-provenance.md. Its estimator_stage is the container's stage.
result = Posterior(
    draws=(SampledVariable("rate", np.ones((2, 3))),),
    coordinates=(
        Coordinate(name="chain", labels=(11, 23)),
        Coordinate(name="draw", labels=(0, 1, 2)),
        Coordinate(name="unit", labels=("u3", "u1")),
    ),
    provenance=provenance,
    sample_stats=(SampledVariable("diverging", np.zeros((2, 3), dtype=bool)),),
    log_likelihood=(SampledVariable("outcome", np.full((2, 3, 2), -1.0), ("unit",)),),
)
```

Replace the supplied arrays with JAX or Torch arrays to retain native computation
and gradients. Construction validates metadata, shape and dtype without reading
array values, moving devices, detaching graphs or promoting precision. Generic
typing preserves the supplied array type. A container is a Python reporting/data
object, not a registered JAX pytree or an estimator-native posterior distribution.
It may be constructed inside a traced function; returning it directly from JIT
is not qualified. Backend transfer and differentiation through transfer remain
separate operations.

The frame is frozen but native arrays retain their backend's mutability. Call
`validate()` before reuse after mutation; snapshots do this automatically.
Metadata immutability is not a content digest for live arrays.
Container/variable equality uses object identity; compare arrays and metadata
explicitly when numerical equality is intended. Values can include
NaN/infinities: no failed sample or unit is deleted, and no count is silently
renormalized. This container does not certify the values as valid posterior draws.
Readers must apply the independently declared adequacy/failure policies.

Log likelihoods have exactly one event dimension, `unit`, with explicit unit IDs.
They use real floating arrays and retain the full unit population. Whether a unit
likelihood was integrated over latent variables is part of the
[likelihood-target contract](design/likelihood-targets.md) and its provenance;
the container cannot establish it from labels or array shape. MCMC R-hat/ESS
values are available through the [optional named diagnostic adapter](mcmc-diagnostics.md);
adequacy decisions and retained diagnostic history remain project/gate obligations.
One stored likelihood variable is not automatically a qualified comparison score.

## Importance weights

Record weighted draws, such as importance samples, with their unnormalised log
weights in the sample statistic `log_weight`:

- It has no event dimensions and a real floating dtype: one value per member and
  draw. Construction refuses other layouts under this name.
- Only the sample statistic has this meaning. A parameter that happens to be called
  `log_weight` is an ordinary parameter and is never read as weights.
- All values share one unknown additive constant. Subtract the largest value and
  normalise over all members and draws together. Weights that are known only up to
  a different constant per member must be put on a common scale first.
- `-inf` is a zero weight. If every weight is zero they cannot be normalised. NaN and
  `+inf` are kept as supplied and are not valid weights; readers must refuse or
  count them.

`result.log_weights` returns the array, or `None` when no weights are recorded.
Without recorded weights, treat draws as equally weighted unless their producer
says otherwise. Check this before computing any summary: treating weighted draws as
equally weighted gives wrong answers without an error. `diagnose_mcmc` refuses
weighted draws, because R-hat and ESS assume equal weights. Generic ArviZ summaries
of `to_arviz` output do not use `log_weight`.

Weights follow the draws through `write_netcdf` and `load_netcdf`. After a partial
load that left the weights unread, `log_weights` raises instead of returning `None`.
The container does not check that the weights are right for the stated target or
that they are adequate; see [importance diagnostics](unit-integration.md).

## Optional ArviZ 1.x and netCDF

Install `op_infer[arviz]`. Core imports and native data-model use need none of
ArviZ, xarray, netCDF4, JAX, Torch or flepimop2. Only the optional adapter imports
I/O libraries when used.

Contextual fragment: Contextual fragment requiring complete independently constructed provenance; the linked complete consumer tests the operation.

```python
from op_infer.adapters.arviz import from_arviz, load_netcdf, to_arviz, write_netcdf

# Every value must already be an unmasked NumPy array. Explicitly transfer and
# detach native values before constructing a host container for reporting.
tree = to_arviz(result)
restored = from_arviz(tree, expected=provenance)
write_netcdf(result, "posterior.nc")
restored_from_disk = load_netcdf("posterior.nc", expected=provenance)
```

`write_netcdf` writes the same snapshot as `to_arviz` with lossless HDF5 zlib
compression (level 4 by default) and the byte-shuffle filter, through a
temporary file that is flushed and renamed into place. An interrupted write
therefore leaves no partial snapshot, and an existing file is replaced only with
`overwrite=True`. Compression changes storage only: values, dtypes, coordinates
and digests are unchanged and `load_netcdf` checks them exactly. Savings depend
on the values: continuous MCMC draws usually shrink only about 10%, while
count-like, integer-valued or repeated entries, such as projected incidence,
often shrink to between a tenth and a half of their uncompressed size. Nothing is
downcast; convert to float32 yourself before snapshotting when the scientific
precision allows it, and store numeric arrays in snapshots rather than JSON.
`complevel=0` writes uncompressed storage. Calling `tree.to_netcdf(...)`
directly remains supported and keeps xarray's uncompressed default.

`load_netcdf` can load part of a snapshot. `variables` names posterior-group
variables and `groups` names the groups to load (it must include `"posterior"`).

Contextual fragment: Contextual fragment requiring complete independently constructed provenance; the linked complete consumer tests the operation.

```python
partial = load_netcdf(
    "posterior.nc", expected=provenance, variables=("theta",), groups=("posterior",)
)
```

The header, provenance and group membership of the whole file are always checked.
In each loaded group, the coordinates and every declared variable's dimensions,
shape and dtype are checked from metadata. Only the loaded variables are read and
compared with their digests; variables and groups left out are not read, so this
call cannot detect their corruption. Load the whole snapshot to verify it
completely. `variables` selects only within the posterior group: a loaded
`sample_stats` or `log_likelihood` group is read whole, so leave it out of
`groups` to avoid reading it. Coordinates used only by unloaded variables are
omitted. Unknown, repeated or empty selections are refused.

The result keeps the provenance of the whole snapshot even though only part of
it was verified. `partial.selection` therefore records the scope: `verified`
lists, per group, the variables read and checked (exactly those held) and
`unread` the recorded variables that were not. A complete load has
`selection=None`. `to_arviz` and `write_netcdf` refuse a container with a
selection, and `dataclasses.replace` keeps it, so a part is not republished as
the snapshot by default. Dropping the selection or rebuilding the container is
an explicit caller decision that this check cannot see.

ArviZ 1.x uses `xarray.DataTree`, not the legacy `InferenceData` interface. The
adapter uses [ArviZ's nested-group conversion](https://python.arviz.org/projects/base/en/stable/api/generated/arviz_base.from_dict.html)
and [xarray's netCDF support](https://docs.xarray.dev/en/stable/generated/xarray.DataTree.to_netcdf.html).
It writes `posterior`, optional `sample_stats` and optional `log_likelihood`
groups with explicit `sample_dims`. Variables can have different event dimensions
in different groups, even when they share a name. Generic ArviZ consumers may
assume chain semantics; select the actual seed/draw dimensions explicitly, and
never relabel training seeds as chains to calculate MCMC diagnostics.

Snapshots copy arrays and preserve coordinate order, variable order, dimensions,
bool/integer/float32/float64 values and source dtype interpretation, including
noncontiguous and non-native-endian inputs. Float16, wider floats, masks, complex
and object arrays require explicit caller-side conversion; no silent promotion
or truncation is performed. Restored values are detached NumPy arrays, not native
graphs. Round trips preserve non-finite likelihood outcomes instead of dropping
them. File loading eagerly copies the loaded values and closes its file handles.

The versioned header embeds the shared complete provenance, coordinate/layout
metadata and existing `ArtifactReference` digests of canonical little-endian
C-order numeric bytes. Restoration first requires independently supplied expected
provenance, then refuses missing/unknown schema, undeclared groups/variables,
changed coordinate/sample meanings, dtypes and array corruption. Arbitrary or
legacy sampler trees require an explicit adapter; provenance is never invented.
Header/digests are self-recorded integrity checks, not authentication against a
malicious replacement, availability checks on referenced artifacts or proof of
their scientific meaning. The separate [posterior store](posterior-shards.md)
adds an explicitly required local availability closure and guarded incremental
shard coverage; it does not authenticate caller expectations. Direct `tree.to_netcdf` calls keep xarray's file-writing and overwrite behavior;
`write_netcdf` adds atomic replacement only. Concurrent publication of one path
is not coordinated; manage output paths accordingly.

Run `just ci` for core submission checks. After installing `arviz`, run
`just qualify-posterior` for strict typing with the real optional dependencies and
actual DataTree/netCDF cases. With JAX and Torch installed,
`just qualify-native-posterior` requires both backends and tests JIT/autograd and
mixed-backend refusal. CI runs snapshot qualification at Python 3.12 and 3.14 and
native graph checks in the existing required CPU qualification job. These
explicit recipes fail on missing dependencies; a skipped optional suite is not
reported as successful qualification.
