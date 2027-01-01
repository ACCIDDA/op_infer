# Held-out synthetic SBC and new-unit projections

This example continues the [native smoke](synthetic-native-smoke.md) with the
same retained population NPE model. It performs no training or NUTS sampling.
The model reached its epoch cap before convergence; every held-out row remains
adequacy-unassessed. Eight IDs exercise inference and projection wiring, without
a calibration, uniformity, coverage or application-accuracy verdict.

## Fixed identities and targets

`examples/synthetic_heldout_plan.json` fixes IDs 0–7, all keys, the five original
model/bank/split digests, the observed-data checksum and resource limits. Each ID
has one full-prior truth with fresh independent individual effects and one fresh
four-unit dataset from the checked DOPRI5/64-substep generator. Normal observation
noise is separately addressed by channel; censor statuses are generated afresh.
Neither existing readings nor bank validation rows become held-out observations.
There are no replacements after numerical or conditioning failure.

Each dataset conditions the unchanged model once for 256 population draws. The
existing native adapter retains its original model provenance and finite-value
guard. A separate derived provenance binds the complete fresh cohort, mesh,
numerical/derivative qualification scopes, intended population marginal,
original model and training identity, exact float64/float32 condition bytes and
sampling key. Its learned approximation remains unqualified. Native provenance
and derived provenance reference the same verified netCDF numeric payload.

The existing serial `run_sbc` runner receives captured truth/data callbacks;
callbacks verify its built-in parameter, simulation and estimator addresses and
record the mapping to actual generation/conditioning keys. Data generation and
conditioning are never repeated inside a callback. Each ID has a distinct SBC
directory, and the original observed feature matrix supplies the exact-equality
control. An equality refusal counts as failure; equality alone is not evidence
of RNG reuse. Receipts separately check named root/channel address separation
from the observed dataset, all 512 training/validation rows and training keys.
The unchanged joint prior derives scalar streams with `/prior/<name>`.

Three latent population coordinates use the existing deterministic midrank PIT.
Counts promote float32 draws to float64 before comparing with float64 truth,
matching `calibrate.pit`. Contraction uses posterior SD with `ddof=1` divided by
prior SDs 0.2, 0.2 and 1. Independent draws have no fabricated MCMC ESS or R-hat;
adequacy remains unknown. Sigma and time origin are descriptive pushforwards.

## Bounded exchangeable new units

Projection uses the first 16 draw IDs and four new exchangeable units,
`new-u0` through `new-u3`. It is not a conditional forecast for the old units.
The exact native float32 population values are promoted to float64; promotion
recovers no precision. Fresh individual effects and observation noise are keyed
by row and draw identity, independent of traversal.

A host loop writes groups of four in forward order, then groups of eight in
reverse order. Both passes use exactly the same addressed inputs. Compressed
NPZ batches contain numeric unit slots, raw means/readings, statuses and values;
a content-addressed shared design supplies times and masks. Per-draw comparisons
require exact dtype, shape and numeric bytes, with at most two batches resident.
There is no outer vmap or rematerialization around the ordered numerical guard.

## Failures, commands and limits

The row CLI is `python -m examples.run_synthetic_heldout --help`. It requires one
ID, a fresh owned output directory, the retained model and observed NPZ, and the
independently checked shared-design checksum. It does not schedule processes.
An external reviewed controller must bind immutable source/runtime/input hashes,
enforce four CPUs, 8 GiB, zero swap and 20 minutes per row, and run at most one
row at a time. The fixed campaign permits eight truth generations, eight
conditional calls (2,048 draws), and 256 four-unit projection calls: at most 264
four-unit forwards total. Training epochs, NUTS transitions and new bank rows
are zero. There are no retries or replacement IDs.

Every row declares generation, conditioning, rank, 16 primary projections,
16 parity projections, 16 comparisons and unassessed adequacy. Failures retain
original and secondary synchronization traces, truth/keys, actual failed forward
and observation outputs, raw invalid native draws, and completed values from a
failed partial batch. A later projection failure preserves a completed rank.
SBC `written` includes newly written failures; attempted and unrun denominators
remain explicit. Numeric arrays use NPZ and verified `write_netcdf`/`load_netcdf`
snapshots, with no silent overwrite.

`just qualify-synthetic-heldout` runs manufactured addressing, precision,
observation, full-row composition and failure controls. These use fixed boundary
results; they perform no trajectory evaluation, model training or scientific
posterior sampling. Native eight-ID outcomes require a separately reviewed
source/archive, controller and retained-model execution freeze. Source tests and
finite completion alone do not establish calibration.

## Fixed eight-row execution

Frozen source `4de2443142442a0faf2ff3a11f893b2d263587e7` completed the
fixed IDs 0–7 once each in fresh serial processes under the declared hard
resource limits. All eight attempts completed; none failed, remained unrun,
resumed an existing row or received a replacement. The run made eight fresh
truth generations, eight conditional calls with 2,048 total population draws,
and 256 projection calls, totalling 264 four-unit forwards. It performed no
training, NUTS transitions or bank generation.

Each row wrote one SBC record, three population ranks, a verified posterior
snapshot and descriptive population pushforwards. All 128 per-draw comparisons
across the primary and parity passes matched exactly in dtype, shape and bytes.
The different batch sizes and traversal orders retained identical addressed
new-unit effects and observation noise. The retained model's epoch-cap and
constant-context warnings remain part of every row's provenance; all eight rows
remain adequacy-unassessed. Completion and parity qualify this finite example's
composition, without establishing calibration, coverage, convergence or
application accuracy. The hard limits do not supply a measured peak-RSS or
scaling claim.
