# Fixed-bank design recovery

`DesignStudy` provides fixed-bank simulate/refit/predict comparisons, scheduled by
`trade_study.run_grid`. Install `op_infer[study]` (trade-study >=0.4). It returns
trade-study `ResultsTable` summaries, suitable for its native `extract_front`.
The core defines no scoring rule, optimizer, sampler or executor.

Declare candidate `models`, named `DesignDefinition(observe, cost)` entries, a
`generate(model, parameter_key, simulation_key)` callback, a design-aware
`fit(model, design, training_data, key)` callback and a proper predictive
`score(model, fit, held_out, key)` callback. A generator makes one full cohort;
each design projects that same cohort into `DesignObservation(training,
held_out, target)`. Parameter and simulation keys are independent; the full
cohort is shared across designs for common random numbers. Preserve the training
acceptance rule and likelihood support in these callbacks and their provenance.
The workflow introduces no additional filtering.

The caller must ensure the fitting and held-out observations are separated,
that every alternative is genuinely refitted, and that design covariates/counts
are available to each estimator. `DesignFit` retains the full posterior (including
any inferred end-of-window state), its estimator reference, diagnostics and an
explicit adequacy verdict. Each design/model needs a `DesignGate` with exact
estimator and calibration artifact references. Only `pass` permits execution;
`underpowered pass` remains unavailable. These are caller-supplied evidence
references, not automatically verified calibration or the general Gate API.
A changed estimator requires new evidence/provenance and a new output directory.

Scores are `UnitPredictiveScores(values, unit_ids, target, unit_kind)` with one
held-out log predictive density per declared independent unit or independent
cluster. Integrating shared parameters/latent states and qualifying numerical
or Monte Carlo approximations belongs to the scoring callback. Unit identities,
score semantics and held-out targets must match across models. The paired reading
rule uses the mean score difference and its sample standard error; above +2 SE
favors the generator, below -2 SE favors the alternative, and the middle is
indistinguishable. `threshold_se` is prespecified. This is a reading rule, with
operating characteristics measured by repeated independent cohorts; it does not
claim an exact test level. Nonfinite scores/arithmetic and fewer than two units
produce a failed contrast. No bad unit is discarded.

## Declared comparison readers

Pass `reading_policy=DesignReadingPolicy(reference, settings, read)` to use a
prespecified comparison rule. The callback receives generator-side and
alternative-side `UnitPredictiveScores`, a fresh settings dictionary, and a
`DesignReadingContext` containing design/model names and the planned cohort ID.
Both score vectors reach the reader in generator unit-ID order as detached,
read-only NumPy copies.
Native target/unit validation, complete paired moments and failure accounting
run first. A failed native contrast skips the reader and cannot become a win.
The callback returns `DesignReading(outcome, diagnostics)`; the study retains its
own paired mean, SE and unit counts, plus the reader's finite JSON diagnostics.
A winner must agree with the sign of the oriented paired score difference.
Malformed/nonfinite output and reader exceptions become retained failed
contrasts, with native moments and diagnostic error metadata.

The artifact reference identifies the declared reader bytes; it does not
authenticate the callable or certify its statistical properties. Include actual
callback source, external audit artifacts and settings in caller provenance.
Settings are deeply detached and canonicalized at construction. Their returned
copies cannot mutate the policy. The manifest binds the reader reference and
settings, so changing either refuses resume. With `reading_policy=None`, the
previous manifest and record contracts are unchanged, including resume of actual
pre-change artifacts.

The executable [known-law example](https://github.com/ACCIDDA/op_infer/blob/main/examples/design_reading_policy.py)
reuses `compare.three_valued_contrast` instead of reimplementing bounds:

| Native reading | Example study outcome |
| --- | --- |
| Separated with an available required audit | Generator or alternative, following the native orientation |
| Tied with an available required audit | Indistinguishable under the declared bounds; no equivalence claim |
| Borderline | Failed/unavailable decision, with the raw borderline reading retained |
| Not assessable, or absent required audit | Failed; never an indistinguishable result |

The example has known normal means (point-mass parameter priors), proper iid
held-out log scores and synthetic injected audit flags. It demonstrates records
and orchestration; the flags are not measured Monte Carlo stability evidence or
applied calibration. It retains one failed audit, one absent audit and one
missing planned cohort per generator:

```sh
python examples/design_reading_policy.py NEW_DIRECTORY
```

Custom readers change only paired comparison reading. The existing joint rule
and confusion-table winner tie-break below remain fixed. A reader does not
provide a custom joint selection policy or automatically implement a consumer's
registered scientific decision. In particular, required audits, thresholds and
multiplicity must be declared by that consumer and independently qualified.

`study.run(directory, replicate_ids=[...], seed=..., n_jobs=...,
cohort_batch_size=1)` writes one
record per design/generating-model/cohort, including per-alternative contrasts,
unit scores and fit diagnostics. Separate processes can run disjoint ID shards.
Stable addresses and an immutable manifest support replay independent of bank
order or shard size. Duplicate workers are refused by per-record locks; a crashed
worker's stale lock requires investigation before deliberate removal. Failures
are complete records and are not retried on resume. The caller's full Provenance,
including code/callback revisions, must identify callback changes.

`cohort_batch_size` is a positive built-in integer (default one). It bounds the
number of generated `(model, cohort ID)` payloads in the parent process's active
bank, independently of `n_jobs`. Each fixed batch dispatches every design for
its cohorts through the existing synchronous trade-study executor, then clears
its bank before generating the next batch, including on executor errors. A batch
counts cohorts across models, rather than that many IDs for every model. IDs
and other small address metadata still scale with the planned bank size.

Batch size is an execution control: it changes neither addressed random keys,
the scientific manifest, stored records nor the planned denominator. Completed
successes and failures are validated on resume. No cohort is generated when all
its design records are already complete. If only some designs completed, generic
cohort data must be regenerated with the original keys for the missing designs;
existing records remain authoritative. The workflow does not promise exactly-once
simulation across interruption of a partial cohort.

The bound applies to parent-owned bank references. Individual cohort size,
callback allocations, worker copies, compiler caches and process RSS are not
bounded by it. A larger batch can expose more parallel work and amortize dispatch
or serialization; no speedup is assumed. Use callbacks whose results depend on
their declared inputs and addressed keys, as batch interleaving changes execution
order. Set CPU threads and device ownership in the caller's worker environment. If a
callback fits with NUTS, also
[share a compilation cache](numpyro.md#many-datasets-of-one-shape) between the workers.


`study.summarize(directory, replicate_ids=planned_ids, seed=...)` includes every
planned ID, counting missing records as failed. It reports favor-generator,
favor-alternative, indistinguishable and failed fractions plus design cost.
The joint rule favors the generator only if every alternative loses, favors an
alternative if at least one wins, and otherwise is indistinguishable; any failed
contrast makes the joint trial failed. Marginal Wilson intervals come from
trade-study. The probability is over all prespecified pipeline trials, including
failures; it is not conditioned on successful fitting. One independent generated
cohort is one replicate. Bootstrap resamples are not extra independent cohorts.
Intervals are marginal; the joint rule does not certify multiplicity control or
gate power. Per-alternative results remain in the underlying records.

`study.confusion(directory, replicate_ids=planned_ids, seed=...)` tabulates, for each
design, the verdict of every planned cohort by generating model: one row per
generator and one column per verdict (`favor:<model>` for each model,
`indistinguishable`, `failed`), with counts and fixed-sample Wilson intervals per
cell. It reads the same records and applies the same provenance validation as
`summarize`; missing records are failed trials, so each row sums to the planned
count. When several alternatives beat the generator in one cohort, the verdict names
the alternative with the most negative standardised paired difference
(`mean_delta / se_delta`, taken as minus infinity when the standard error is zero;
declared model order breaking ties). The intervals are
marginal; `adjustment="bonferroni"` holds the intervals of one row over its columns
simultaneously at approximately the nominal level (Wilson coverage is approximate),
and rows are separate statements. The table does not certify gate power.

Qualify the full pipeline on the intended model/design range before interpreting
recovery. The tests exercise exact normal-normal refits and SciPy predictive
scores, three-way outcomes, aligned units, nonfinite failures, powered-bank
bookkeeping, shared-cohort replay, guarded resume and underpowered gates.
[Unit PSIS/refit recovery](psis-recovery.md) can be composed separately; DesignStudy
does not automatically perform that recovery. Automatic gate-driven retraining,
replicate sizing, paired
information-ordering diagnostics, Fisher screens and EVSI remain open scope.

Plan the fixed cohort bank with native trade-study
`replicates_for_half_width(half_width, confidence=...)`, then pass the complete
`range(n)` to execution and summary. This plans worst-case marginal Wilson
interval precision; it is not statistical power or a sequential stopping rule.
Use the same independent cohort IDs for every paired design.

## Reusing an amortized estimator

A `fit` callback can condition an already trained estimator instead of optimizing
one for every generated cohort. Prepare one frozen estimator per candidate and
design before evaluation. Bind the weights, architecture, preprocessing, supported
cohort sizes and training-bank identity into its `ArtifactReference`; bind its
calibration/SBC evidence to that exact estimator and design in `DesignGate`.
References declare identities; the package cannot authenticate the supplied
weights or establish calibration from a hash. A changed network needs new
calibration evidence. The callback must return the declared estimator reference;
a different reference is a counted failed fit. Changed gate references also
invalidate resume of an earlier study.

Pass only `DesignObservation.training` to the conditioning network. Keep the
training bank independent of evaluation cohorts, with separate addressed random
streams and retained identities. Held-out observations belong only in the score callback.
Refuse cohort sizes outside the network's training/qualification scope, or name a
separately gated estimator for each size. Variable-size encoders require their own
size and masking qualification; an accepting Python signature does not supply it.

Run the complete synthetic example:

```sh
uv run --extra study python examples/amortized_design.py /tmp/amortized-design
```

It reuses the exact normal-normal conditioning map as a stand-in for a network.
Eight independent units each have their own latent mean, four fitting observations
and one held-out observation; predictive score units are therefore independent.
There is no neural training. A separately addressed synthetic bank illustrates
bank provenance but does not train this map. Independent Gaussian conditioning
controls bind toy gate evidence to the map, bank and source. These controls make
no claim about applied SBC or learned-estimator quality. The example retains bank
arrays, control receipts, all cohort outcomes and a separate compute-cost file.
Its tests exercise changed weights, invalid sizes, held-out isolation, nonfinite
control refusal and immutable preparation records. Existing output/preparation
directories are refused before any file is overwritten.

Pay training, preprocessing and calibration costs once per design/model; retain
those costs separately from per-cohort conditioning/scoring costs, including
failed attempts. `DesignDefinition.cost` is experimental burden, not compute. The
example records measured one-time bank/control preparation and zero training
seconds because it uses a closed-form map. Per-cohort conditioning/scoring costs are not measured by this example; its
preparation timing does not estimate the training cost of a real network.
The design cost of 32 counts fitting observations and excludes the eight
validation observations. For native sbi fits,
reuse the adapter's bank/checkpoint/provenance records and retain the effective
bank and runtime identities rather than inventing a second training protocol.
