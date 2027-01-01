# Native masked-cohort NPE

Install `op_infer[sbi]` and use `op_infer.adapters.sbi`. The qualified CPU
fitting/checkpoint boundaries are sbi 0.27.0 and 0.28.0, with minimum and current
Torch checked separately. Both use the native TensorBoard tracker interface.
The dependency range stops at 0.28.0; private checkpoint layouts reject other
versions. This bounded adapter wraps single-round NPE/MAF training in float32.
It does not implement flows, calibration gates, automatic gate-driven retraining
or multi-round proposals. Existing indexed-CUDA interfaces retain their separate
device qualification; the new 0.28 controls described below are CPU evidence.

`NpeSettings` records the complete scalar parameter names, feature dimension,
maximum design unit count, architecture, training controls, `RandomKey` and
execution device. Use `device="cpu"` or an explicit target such as
`device="cuda:0"`; unindexed CUDA and unavailable devices are errors.
`fit_npe(theta, observations, prior=..., settings=..., provenance=...)` consumes
aligned `(simulation, parameter)` and `(simulation, design_unit, feature)` native
Torch tensors. Training banks remain CPU-resident; the native prior's parameter
tensors must be on the declared training device. Record the same prior,
observation support and acceptance rule used to create the simulation bank; the
adapter applies no plausibility filter.
Exact installed versions come from
`sbi_backend_versions(device=settings.device)`. CUDA records additionally bind
the Torch CUDA runtime, device name and compute capability. The canonical
settings reference from `npe_settings_reference(settings)` must match the
supplied complete `Provenance`.

An absent unit has an all-NaN feature row. Partially missing rows and infinities
are errors; encode within-unit missing features explicitly in the observation
design rather than confusing them with absent units. Each cohort computes its own
count, pools the present unit embeddings by their mean and appends count divided
by the declared design size. With `mask_probability > 0`, training mode removes
one present unit per selected cohort, retaining at least one when possible.
Evaluation and sampling do not apply removal. The embedding handles an empty
cohort numerically, but that does not establish that its posterior equals the
prior; calibration must cover any count/design regime used for reporting.

Training explicitly sets `exclude_invalid_x=False` and `z_score_x="none"`.
Missing units pass to the custom embedding, and a runtime count check refuses any
unexpected exclusion of simulation rows. Native sbi may log its generic NaN
warning; the all-NaN absence convention is intentional here. `NpeFit` retains the
native density estimator, settings, provenance, simulation count and native epoch
counter. A small fit reaching its epoch limit is not calibration evidence.

`NpeEnsemble((fit_a, fit_b, ...)).sample(observation, per_seed=..., key=...)`
draws the same count from every seed and returns native named `Posterior` values
with separate seed/draw coordinates. Seeds are not MCMC chains. Include latent
state components in `parameter_names` and training targets when a subsequent
forecast must start from an inferred end-of-window state. Members must agree on
the full model/prior/design/code/target and controls apart from their training
keys; effective Torch CPU seed collisions are refused. Reporting records include
member weights/settings, conditioning content and the sampling address.

At the qualified sbi 0.27.0/0.28.0 CPU boundaries, sampling calls the native density estimator
directly because `DirectPosterior`
rejects the NaN-conditioned cohort. This also bypasses its bounded-prior leakage
correction. The adapter therefore requires a supplied prior with full real-vector
support. Transform bounded parameters first, for example with declared logit
coordinates, and record the transformation in prior/parameter provenance. No
bounded-support correction is silently approximated.

In each transform of the native network, the first parameter in the order receives no data,
and the order is shuffled between transforms. If one parameter came first every time, its
posterior would be a Gaussian with the mean and standard deviation of its prior, whatever
the data. `fit_npe` therefore builds the network again until the order cuts off no
parameter, and refuses `num_transforms=1` for two or more parameters. Versions up to 0.0.4
did not check this, so `load_npe` warns about affected fits. The ranks of the parameter
alone can pass SBC, and do so for a Gaussian prior. Check the contraction as well, or use
a test quantity that depends on the data, such as the parameter times the mean of the
observations.

A set embedding with few units can start with all units of a layer at zero for all data.
Training does not repair this, and no parameter then depends on the values of the data.
For standard normal data, `hidden_features=8`, `latent_dim=4` and `embedding_dim=4`, this
happened for 3% of 3,000 keys, and for 9% with positive data that were not standardized.
It never happened with the default sizes. `fit_npe` checks the first 256 training
simulations and builds the network again if a layer is zero for more than 90% of them.

- Training can also do this, mostly with a large `learning_rate`. `fit_npe` then warns.
- The check covers all cohort sizes together. A small network can still ignore the values
  of cohorts of one size, so check that the posterior changes with the data for each size.
- A fit saved by version 0.0.4 or earlier cannot be checked without its data, and
  `load_npe` does not warn about this. Fit small networks again.

Native Torch training/sampling use scoped addressed CPU and, when selected, CUDA
RNG states plus a float32 default dtype, restoring the caller's states and dtype
afterwards. CPU and CUDA replay are each qualified within a fixed runtime; draws
are not promised to agree across devices. These native global contexts require
serialized calls within a process; use separate worker processes for concurrent
fitting and one process per CUDA device. The data model does not eagerly import
Torch/sbi. Seed ensembles can be retrained and independently re-gated after an
initial gate failure; a changed ensemble needs new provenance and a new
calibration record.

`save_npe` atomically writes native state tensors and primitive metadata;
`load_npe(path, expected=independently_supplied_provenance)` uses weights-only
loading and reconstructs the declared architecture. Schema, exact runtime,
settings, scientific provenance and tensor-state digests must agree. This is an
integrity/compatibility check, not authenticated publication or cross-version
migration. Native estimator Python objects are never serialized.

Required optional CI runs real CPU fits with qualified sbi and minimum/current
Torch, analytically specified
mean/count embeddings and gradients, training/evaluation masking, fixed seed
contributions, RNG restoration, provenance refusal and exact snapshot replay.
The separate CUDA qualification test runs real native fitting, CPU-bank transfer,
device-resident sampling, addressed replay, RNG restoration and guarded snapshot
reconstruction:

```bash
python -c "import sbi, torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
pytest -q tests/test_sbi_npe_cuda.py
```

A skip is not CUDA qualification. The command requires a CUDA Torch build, sbi
and an available `cuda:0` device. Training checkpoint/resume remains explicitly
CPU-only; inference snapshots support the declared CPU or CUDA device.
Scientific use additionally needs powered calibration on the intended design,
including missing-unit strata, before using its design/recovery estimates.

## Large banks and training checkpoints

With qualified sbi 0.27.0/0.28.0, `fit_npe(..., borrow_bank=True)` keeps the original observation
storage instead of materializing sbi's filtering, concatenation and initialization
copies. Inputs must be contiguous CPU float32 Torch tensors without gradients.
For a NumPy `.npy` bank, use `torch.from_numpy(np.load(path, mmap_mode="c"))`.
The copy-on-write mapping gives Torch a writable view without permitting writes
to change the file. Keep both tensors and their backing files immutable while
fitting. Validation and checkpoint bank hashing read the entire bank in bounded
chunks; a memory map does not make those reads free.

Native sbi still owns the loss, split, batch sampling, optimizer, standardization
and early stopping. Parameter standardization materializes the training **theta**
subset, and index/sampler storage grows with the number of simulations. Batch
activations, model/optimizer state and file-backed resident pages also use memory.
This option removes full **observation** copies; it does not promise constant
resident memory, arbitrary iterators, multi-round inference or a one-copy bound
for large parameter matrices. A borrowed bank remains on CPU while native sbi
moves training batches to the declared CUDA device. Inputs requiring bank
dtype/device/layout conversion are refused rather than silently copied.

One separate-process synthetic run on Linux, Python 3.13, sbi 0.27.0 and
Torch 2.14.1 CPU used an 8,192-row, 256-unit, eight-feature bank (64.06 MiB),
one thread and four completed epochs:

| Observation storage | Peak process RSS (MiB) | Fit elapsed time (seconds) |
| --- | ---: | ---: |
| Native sbi copies | 710.03 | 12.41 |
| Borrowed memory map | 538.38 | 11.59 |

The final tensor-state digests agreed exactly. These are individual descriptive
measurements, including imports and mapped resident pages, rather than a scaling
law or a production-bank qualification. The full records retain source/runtime
identities: [native](assets/npe-training/result-native.json) and
[borrowed](assets/npe-training/result-borrowed.json). They used one transform. The script
now uses two, because one is refused for two parameters, so its times, memory and digests
differ from these. To run it in fresh processes:

```bash
python examples/npe_training.py /tmp/npe-memory --rows 8192 --units 256 --features 8 --prepare
python examples/npe_training.py /tmp/npe-memory --rows 8192 --units 256 --features 8 --mode native
python examples/npe_training.py /tmp/npe-memory --rows 8192 --units 256 --features 8 --mode borrowed
```

To train in chunks, hold `settings` and its provenance fixed for the entire run:

Contextual fragment: Contextual fragment requiring exact ordered training bank, prior, settings and provenance; the linked complete consumer tests the operation.

```python
fit = fit_npe(
    theta,
    observations,
    prior=prior,
    settings=settings,
    provenance=provenance,
    borrow_bank=True,
    checkpoint_path="training.pt",
    until_epoch=60,
)
# A later process uses the same ordered bank and independently supplied contract.
fit = fit_npe(
    theta,
    observations,
    prior=prior,
    settings=settings,
    provenance=provenance,
    borrow_bank=True,
    resume_from="training.pt",
    checkpoint_path="training.pt",
    until_epoch=120,
)
```

Here the full budget must allow at least 120 completed epochs. `until_epoch` is
cumulative and must be an integer from 2 through `settings.max_epochs + 1`.
The upper limit preserves the existing adapter's native sbi convention:
`max_epochs` is passed as an inclusive, zero-based native epoch limit. Omitting
`until_epoch` uses that full budget. Early stopping can finish sooner; a chunk
does not reset its patience or authorize additional training past the full budget.

CPU training checkpoints contain primitive metadata and state tensors for the
last completed optimizer step, Adam moments, best validation weights/loss,
patience counter, train/validation indices, loss history and Torch CPU RNG. They
are captured before native sbi may restore best validation weights at an epoch
limit. Saving only the returned estimator and optimizer after that restoration
would pair different training states. Checkpoints are separate from `save_npe`
inference snapshots.

The default saves after every completed epoch. `checkpoint_interval=k` saves
the first epoch, every kth epoch and the requested chunk limit. Early stopping
or preemption can leave an older complete boundary; an incomplete epoch never
replaces it. Saving uses an atomic file replacement. A failed write preserves
the preceding checkpoint, though durable storage across machine/power failures
still depends on the filesystem.

CPU resume refuses changed scientific provenance, settings, exact runtime versions,
ordered effective float32 bank content or checkpoint integrity. Paths and file
names alone are not bank identities. No simulation bank, prior object, trainer
or estimator Python object is pickled. This is a compatibility/integrity boundary,
not authentication of an untrusted publisher. The private native training hooks
are qualified only for sbi 0.27.0 and 0.28.0; other versions are refused for these options.

Run the complete small example in separate processes:

```bash
python examples/npe_training.py /tmp/npe-demo --until-epoch 2
python examples/npe_training.py /tmp/npe-demo --resume
```

It writes inference snapshots and JSON records with source/runtime provenance,
completed epochs, elapsed time and peak process RSS. Required native CI compares
the result with an uninterrupted process at current and minimum Torch versions.
Tests also compare native and borrowed storage, optimizer moments, splits,
losses and RNG, including interruption and native early stopping. These checks
establish execution replay on the stated boundary, not scientific calibration.

For fresh-process CPU/CUDA phase timing, storage comparisons, phase-local memory
records and the retained limitations, use the separate
[fixed-work NPE performance pilot](npe-performance.md). It does not change this
adapter's scientific qualification or checkpoint boundary.

## Version migration and independent Gaussian control

The [sbi 0.28 release](https://github.com/sbi-dev/sbi/releases/tag/v0.28.0)
replaces `summary_writer` with a tracker and changes native training/snapshot
behavior. The adapter uses `TensorBoardTracker` on both qualified versions and
retains its primitive/tensor checkpoint and weights-only inference schemas.
The upstream native trainer `load()` unpickles a trainer object; it does not
provide this adapter's independently expected provenance, bank/settings/runtime
checks or weights-only reconstruction boundary. Native full-object save/load is
therefore not substituted for the existing guarded formats.

Exact runtime provenance remains required. A 0.27 artifact is not automatically
migrated into a 0.28 run: changed versions fail existing runtime/provenance checks.
Retain the old environment/artifacts to reproduce an old run, or refit and
qualify a new execution explicitly. Cross-version equality of fitted weights or
scientific results is not promised.

Run the fixed synthetic reference into a new empty directory:

```sh
python examples/npe_gaussian_reference.py /tmp/npe-gaussian-reference
```

The model has two independent standard-Normal parameters and iid unit readings
with mean `theta[0] + 0.3*theta[1]` and variance one. The fixture uses 4,096
training rows, a fixed 121-epoch native budget, and nine prespecified conditional
cases (one/two/three observed units, each at -1/0/1). Independent Gaussian
conditioning supplies exact posterior means/covariances. Admission requires
absolute mean errors at most 0.35 exact marginal SD and marginal variance ratios
between 0.5 and 1.8. These are bounded synthetic accuracy controls, not a general
calibration tolerance.

It also retains 32 independent held-out SBC inputs, draws, ranks, interval
coverage and failures. That bank is explicitly underpowered and descriptive;
zero sampling failures is not a calibration certificate. Checkpoints, native
fit, input hashes, source/runtime provenance, all conditional draws/results and
per-attempt records remain on disk. Intermediate native checkpoints are saved
every ten epochs; the command exits unsuccessfully on failed conditional gates
or sampling attempts. Existing nonempty output directories are refused to
preserve earlier evidence.

`just qualify-sbi` requires actual native dependencies and checks fitting,
masking, memory-map/borrowed banks, safe snapshots, corruption/provenance refusal,
interrupted-epoch recovery, early stopping and exact continuation. Required CI
runs both sbi versions against minimum/current Torch, compares separate-process
resumed and uninterrupted fits, executes the Gaussian control and retains its
artifacts even when a job fails. CPU qualification does not replace GPU or
applied-model qualification.
