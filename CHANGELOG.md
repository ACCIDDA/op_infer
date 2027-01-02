# Changelog

## [Unreleased]

- Fix the global step of `global_identifiability` on systems without `/proc` and `ps`,
  such as Windows. It ended with an error at the first memory check and now runs without
  the memory limit, as documented (#24).
- Add `op_infer.adapters.compilation.record_compilation`, which reports the JAX programs
  compiled during a block and the time that takes. The NumPyro guide now explains how to
  compile the sampler once for many datasets of one shape: a persistent compilation cache
  together with `jit_model_args=True`; the second setting alone saves no time. Defaults
  are unchanged (#197).
- Add `local_identifiability` and `global_identifiability` for models compiled by
  op_system. The first tells in exact arithmetic, and usually in less than a second,
  which parameters, initial states and derived quantities an observation scheme would
  determine. The second asks StructuralIdentifiability.jl whether the values are unique,
  with a time and a memory limit; the local answer is kept if a limit is reached (#24).
- Fix NPE fits in which one parameter did not depend on the data. Its posterior was a
  Gaussian with the mean and standard deviation of its prior. For some training keys,
  the native network placed the same parameter first in every transform. `fit_npe` now
  builds such a network again; results for other keys are unchanged. It refuses
  `num_transforms=1` for two or more parameters and resuming an affected checkpoint, and
  `load_npe` warns about affected fits (#189).
- Fix NPE fits with small set embeddings that ignored the data because all units of a
  layer were zero from the start. `fit_npe` now builds the network again if a layer is
  zero for more than 90% of the data; results for other keys are unchanged. It warns if
  training makes a layer zero for all data (#191).
- Add a worked within-host example that compiles equations with op_system, solves
  batches of parameter sets with op_engine, scores a censored log-scale readout with
  a host hierarchy, and fits it with NUTS and masked-cohort NPE, each with SBC (#147).
- Add `CensoredStudentTObservation` for continuous readings with outliers and detection
  limits. It has the status codes, limits and cell data of `CensoredNormalObservation`.
  Log tails are accurate in NumPy, JAX and Torch, also where the probability is too small
  for the dtype. Results of the other laws are unchanged (#188).
- Add `MultinomialObservation` for counts of several categories with one total, such as
  differential cell counts, with optional Dirichlet-multinomial overdispersion. It takes
  logits on the last axis and returns one factor per vector of counts (#188).

- Bound DesignStudy parent cohort-bank retention with an explicit positive
  `cohort_batch_size` (default one), dispatching all designs per batch through
  trade-study. Addressed keys, manifests, complete failure denominators and
  guarded resume are preserved; individual payloads and worker/RSS memory remain
  outside this count bound (#38).

- Reconcile the completed October workstation GPU qualification with the older handoff status, retaining exact source identities and the separation between historical operation coverage and new device campaigns (#178).

- Require op_system 0.11.0 in the optional `op` extra so older compilers cannot silently omit declared impulses. The engine floor remains 0.9.0; checked-stage CI uses released engine 0.11.0, and current compiled-inference CI uses system 0.13.0/engine 0.11.0 while retaining the historical pair (#167).
- Add a required test-only strict Array API CPU slice for masked Gaussian mean information and native posterior/log-weight containers under standard revisions 2024.12 and 2025.12. Distribution/RNG lowerings remain limited to their qualified native libraries and are explicitly refused on the strict namespace; AD, tracing and devices retain separate qualification scopes (#175).

- Correct spacing in the `importance_pareto_k` refusal message and in the `Coordinate` and `Posterior` docstrings (#172).
- Reserve the sample statistic `log_weight` for unnormalised log importance weights and add `Posterior.log_weights`, which raises when a partial load left recorded weights unread. `diagnose_mcmc` refuses weighted draws. A sample statistic already using this name must now hold one real floating value per member and draw; parameters may still use the name, and other snapshots are unaffected (#36).

## [0.0.4] - 2026-12-31

- Refuse integer time grids whose descending order would be hidden by subtraction
  overflow, and refuse cohort time, value or selected-feature conversions that
  would lose numeric precision. Stored cell-data dtypes remain unchanged (#145).

- Add unit-aligned multi-channel cohorts, per-channel masks and cell data, merged per-unit time grids and masked NPE features, with a shared native NUTS/NPE example and independent row-likelihood references (#145).

- Add `DynamicFixedForwardSettings(fitted_origin=True)` with an `origin` factory: the initial state applies at a traced origin before, between or after the output times. Outputs before the origin are observables of the initial state, evaluated at the requested time, with a zero origin derivative. The new third field `DynamicForwardDiagnostics.after_origin` flags them, so code that unpacks this tuple needs one more name. References are unchanged when the option is off (#159).
- Add `hierarchy.CorrelatedNormalHierarchy`: non-centred multivariate Normal effects per individual, each optionally log-normal, with an LKJ correlation prior declared through independent scalar sites. It works with the NumPyro NUTS adapter and SBC; the sbi vector prior refuses it. The guide explains how little few individuals say about a correlation (#146).

- Add `compiled_forward_checked`, an opt-in checked route for the compiled fixed forward. It returns a `CheckedCompiledForward`, whose calls give a `CheckedForwardResult`: the named outputs plus cumulative native validity flags over the initial state and every fixed step. Flags report problems; they do not reject steps or establish validity between evaluated stages. The check policy has its own reference, separate from numerical provenance. Static state maps are refused. The checked route requires the `FixedStageCheckConfig` interface supplied by op_engine 0.11.0; the older minimum permitted by the optional `op` extra does not provide it (#153). It also carries the strict RHS-stage bound flag when the installed engine reports it (#155). `compiled_forward` is unchanged.

- Add opt-in `NutsSettings.collect_warmup`, which keeps warmup sample statistics and phase timings in a `WarmupRecord`, separate from retained draws. An optional `warmup_callback` to `fit_nuts` receives a host copy before retained sampling starts; if it fails, sampling does not start. At its default this option changes neither the settings digest nor the retained draws (#148).
- **Changed default output:** every NumPyro NUTS fit now also records the total Hamiltonian `energy` in its sample statistics, for downstream energy diagnostics. Sampling is unchanged, but the recorded settings list the extra statistic, so **every NUTS settings digest differs from 0.0.3**. Provenance built with 0.0.3 no longer matches `NutsSettings.reference`; rebuild it before fitting (#151).
- Add `DynamicFixedForwardSettings` for the compiled fixed forward: output times become a native `(K,)` input from an `output_times` factory, with `steps_per_interval` equal substeps per interval and a static loop length, so one forward serves units with different times under `jit`/`vmap`. Outputs stay on stored solver nodes, with no interpolation. Solver and mesh references record the rule, not the times, and state that time derivatives include mesh motion. The checked route returns `DynamicForwardDiagnostics` with a per-member flag for finite, nondecreasing times. The fitted-origin option and its pre-origin convention are described above (#159).

- Add optional NUTS settings that reduce retained draw memory: native `thinning` (refused with `collect_warmup`, since NumPyro would also thin the warmup statistics and under-count adaptation divergences) and `retain_sites` (other declared sites are removed natively from each collected transition and recorded as `excluded_sites` in the manifest; requires NumPyro 0.16 or newer). Neither bounds peak memory by a batch of draws; streaming collection is not implemented. At their defaults these options do not change the settings digest (#140).
- Add selective `load_netcdf(variables=..., groups=...)`: the header, provenance and layout metadata are checked as before, but only loaded variables are read and digest-checked. A partial result records its scope in the new `Posterior.selection` (`SnapshotSelection`: the variables verified and those left unread; `None` for a complete load), and `to_arviz`/`write_netcdf` refuse it, so a part is not republished under the whole snapshot's provenance (#140).
- Route per-cell censoring data through `StatisticalModel` channels. Observation laws may declare `required_cell_data` and `optional_cell_data` (keyword names and dtype kinds); `StatisticalModel.log_prob(cell_data=...)` checks that every required array is present and that each has the declared dtype kind, the latent namespace and exactly the shape of the channel's selected cells, then passes them to the law. `CensoredNormalObservation` requires `status`, `lower_limit` and `upper_limit` in a channel (and accepts a traced `scale`), so censored reports are never scored as exact by omission; `ObservationChannel` no longer refuses it. The pipeline reference records each channel's declaration, not the data; channels without declarations keep their identity bytes. `simulate` and `sample_numpy` refuse channels whose law declares any cell data rather than returning uncensored draws as reports or sampling with a different scale. A routed `scale` is outside the prior and pipeline identity (#162).
- Add `CensoredNormalObservation`: per-cell mixed exact, left-, right- and interval-censored Normal reports with explicit integer status (`0`, `-1`, `1`, `2`) and per-cell limits, so a quantified value at a limit stays exact; status and both limit arrays are supplied together. `censor` reports simulated readings with status. Add an optional native, traceable `scale` override to Normal `IIDObservation.log_prob` and the new law; existing values and references are unchanged when it is absent (#144).
- Add selectable NumPyro NUTS chain execution (`chain_method`: sequential, vectorized or parallel), recorded initialization (uniform radius, prior median or declared latent values) and opt-in `jit_model_args` to `NutsSettings`, all in the settings manifest and digest; at their defaults these options do not change the digest. Parallel chains are refused unless the caller has configured enough local devices before JAX starts. Vectorized chains are a distinct estimator setting (on the tested fixture their draws differ from sequential draws for the same key); the guide records exploratory CPU wall time and peak RSS (#11).
- Bound the optional ArviZ and diagnostics extras below 1.4: the current adapters and independent references support the earlier API; ArviZ 1.4 changes ECDF references, power scaling and PSIS behavior and requires separate qualification.
- Make `write_netcdf` publication exclusive without `overwrite` (hard link, with a documented rename fallback), flush the directory entry (tolerating filesystems that cannot), keep replaced files' permissions, use short temporary names, report missing directories directly and state realistic compression savings (#140).
- Add `write_netcdf`, a lossless zlib/shuffle-compressed, atomically written posterior snapshot that `load_netcdf` verifies unchanged (#140).

## [0.0.3] - 2026-12-16

- Retain per-replicate ensemble disagreement and compare observed draws with a matched reference bank, reporting inclusive tail probabilities and failed counts (#135).

- Add saved cross-stage gate preconditions and retained outcome/remedy evidence, checked before evaluation and on record loading (#136).

## [0.0.2] - 2026-12-12

- Forward the documentation job's read-only Actions permission through the release caller so reusable-workflow validation can start nonpublishing preflights and release documentation.

- Complete the core/provider record-field and operation contracts, repair public execution mappings, execute complete published guide blocks and guard source layouts, tutorial classifications and rendered content (#127).

- Document all raw-importance and paired precision/cost record fields and check their rendered descriptions against source, preserving failure, denominator, ownership and uncertainty distinctions.

- Check the public core export/record/method inventory and rendered reference; document local information record fields and execute the actual guide and shared-default examples.

- Add explicit static-map composition to the unrolled compiled fixed forward,
  with post-map observations, split-mesh budgets and schedule-bound provenance
  while preserving no-event identities and default map refusal (#58).

- Replace stale planned-capability claims in the API overview with a task-to-guide
  map and expose the existing hierarchy, Laplace, PSIS and sensitivity references.

- Supply checked analytic diagonal-mixture gradients with explicit numerical
  derivative fallback, fused evaluation accounting and durable incremental
  candidate histories plus a final compatible snapshot (#123).


- Stabilize finite extreme-log cross-entropy reductions without dropping bank rows
  or changing raw integration weights (#122).


- Resolve the root documentation redirect through native Mike alias queries so
  an existing `latest` or `pre` alias is preferred to development documentation.

- Bound Pages artifact visibility checks before deployment, matching the exact
  uploaded ID and name while preserving immutable release documentation.

## [0.0.1] - 2026-12-10

- Make worked vignettes prominent and present the checked exact Normal/SBC
  figure as a complete on-site walkthrough with interpretation and limitations.

- Fit bounded diagonal Gaussian proposal geometry and positive mixture weights
  through native SciPy on retained development banks, with original-law
  cross-entropy and second-moment objectives, work caps and complete refusals.
  Add an illustrated on-site vignette with fresh evaluation and negative controls.

- Add retained bounded multistart Laplace construction and source-bound multimode
  figures, including duplicate, saddle, numerical-failure and missed-mode controls.
  Refuse masked or non-real local Hessians before conversion, preserving their
  original values and masks rather than silently discarding imaginary parts.

- Refresh core/provider README status, badges and workflow links; organize user
  documentation around tasks and distinguish released from development source.

- Connect proposal construction, supplied-node evaluation, complete costs and
  predictive recovery in task guides. Add actual trained NPE reuse diagnostics
  while retaining a closed design gate when powered calibration is absent.

- Group the documentation by task, expose existing qualification guides, and
  replace stale planned-work claims with bounded integration/refit workflows.

- Document and execute gated amortized design conditioning with independent-bank
  receipts, held-out isolation, size/weight refusals and separate preparation costs.

- Allow declared DesignStudy comparison readers with immutable artifact/settings
  provenance, native complete-unit validation and retained reader failures. Keep
  the default manifest/resume contract and joint/confusion rule unchanged. Add an
  executable native three-valued-reader example with complete planned counts.

- Assess paired complete-evaluation precision and charged costs through native
  trade-study, retaining planned failures, conditional denominators and separate
  iid/RQMC/deterministic panels (#102).

- Compose frozen defensive mixtures with declared support/normalization, retained
  construction failures and native development-only cross-entropy weight fitting (#101).

- Add supplied-node whole-mixture importance evaluation with raw read-only arrays,
  staged artifact retention and explicit sampling declarations (#99). Only an
  explicit `NumericalIntegrationError` becomes a failed numerical attempt; ordinary
  callback faults now propagate from the iid wrapper as well.

Initial pre-alpha MIT core source release. Core and provider PyPI publication
remain pending; the GPL provider has no separate release. Verify archival
ingestion independently of the source release.

### Qualification followups

- Qualify native censored/interval Normal scores and curvature against independent
  truncated moments and compare sampled IID observations with reference scores.
- Qualify a frozen continuous field across nonuniform meshes with physical
  measures, common priors/observations and analytic likelihood/gradient references.

- Add native unit PSIS attempts and evidence-bound refit recovery that preserves
  failed diagnostics, with independent Gaussian complement references.

- Add native two-level hierarchical NUTS/SBC and population-marginal survey
  examples with independent references, retained failures and current/minimum
  inference dependency checks.
- Add data-dependent SBC quantities and native power-scaling diagnostics with independent Gaussian references (#57).

- Add stationary Normal AR(1) observations with exact missing-gap marginal factors, native sampling composition and three-backend Gaussian conformance/gradient controls.

- Add retained bounded native Laplace mode/proposal construction with independent multimodal references; correct the optional importance-tail diagnostic sign without changing raw estimates.

- Add portable non-centred Normal/log-normal random-effect declarations and retained iid population-indicator estimates, complemented by the native
  hierarchical qualification above.

- Qualify sbi 0.27.0 and 0.28.0 CPU fitting, tracker logging, retained guarded
  snapshots/checkpoints and matched continuation; add independent Gaussian
  conditional accuracy controls and retained underpowered SBC records (#81).

- Add caller-owned leave-one-unit-out refits with immutable attempt manifests,
  retained failure outcomes and conditional paired summaries delegated to
  trade-study, complemented by native PSIS and qualified recovery above (#19).

- Add explicitly labelled variance reduction, failure-aware Type S/M summaries, and simulated simultaneous ECDF-difference envelopes with finite-rank null support.

- Add caller-owned per-unit defensive-mixture importance integration with actual
  mixture densities, explicit target/draw/attempt identities, raw weight counts
  and ESS, and retained failed/unreadable attempts. Qualify independent Gaussian,
  multimodal and support/failure references. Native bounded Laplace proposal
  construction is supplied separately above; no universal adequacy claim (#18).

- Add an executable compiler/engine/NumPyro analytic control with fixed-mesh
  likelihood and first-gradient refinement, physical-target provenance and an
  explicitly underpowered native-fit calibration bank (#35).

### Release compatibility

- Support the qualified optional sbi range `>=0.27.0,<=0.28.0`. Native CPU
  fitting, tracker logging, snapshots and checkpoint continuation are exercised
  for both versions; neither small calibration bank certifies general adequacy.

### Earlier development increments

The entries below retain the development sequence. Statements about work
remaining at an increment describe that increment; use the current capability
guide and qualification followups above for the release contract.


- Add `compare.three_valued_contrast` and `ThreeValuedContrast`: a paired
  held-out contrast read as separated (`|d| > max(floor, z_K se)`), tied
  (`|d| <= max(floor, 1.96 se)`), borderline in between, or not assessable when
  the scores are non-finite, fewer than two, or the caller's Monte Carlo
  stability check failed. Tested on simulated exact ties and a point mass (#78).

- Add `op_infer.ensemble_calibration`: a descriptive per-member and mixture
  calibration report (`member_calibration`, `MemberRecords`, and
  `MemberRecords.from_draws` to build records from posterior draws): standardised-error
  SD and 50/90% coverage for every member and the mixture, the width gap between
  the mixture and its members, member agreement, per-member rank-flag counts
  (Benjamini-Hochberg) and the validation-loss spread. Nothing is gated. Tested
  against the analytic standard deviations of a mixture of two correctly wide
  members with displaced locations (#72).

- Add `op_infer.audit`: a blind stratified Monte Carlo stability audit for
  sampled per-unit scores. `audit_sample` chooses units from a tail diagnostic
  only (no score enters), `stability_estimate` returns the estimated shift of a
  contrast total with its sampling error and a conservative Monte Carlo standard
  deviation of the total, and `stability_label` returns `stable` or
  `not_assessable` (never `tied`) from caller-supplied ratios; failed audited
  units make a contrast not assessable. Tested against known Monte Carlo noise
  and bias (#73).

- Add `op_infer.stress`: `StressSpec` (a declared generator perturbation recorded
  in the immutable SBC run contract through `run_sbc(..., stress=...)`) and
  `stress_verdict`, which checks from the run manifests that two banks are a
  stress and control pair, then compares the central-interval coverage of an
  unchanged estimator under the perturbation with the control (Wilson intervals,
  failed and unpaired replicates counted, caller-supplied floor and drop). A
  robustness reading, not calibration. Tested against the analytic coverage of an
  exact conjugate posterior under inflated noise (#71).

- Add `DesignStudy.confusion` and `DesignConfusion`: the generator-by-verdict
  table of a replicated design study (favour each model, indistinguishable,
  failed) with fixed-sample Wilson intervals, an optional Bonferroni level over a
  row's columns, and the same stored records, provenance validation and
  failed-trial accounting as `summarize`. An alternative verdict names the
  alternative with the most negative standardised paired difference (#68).

- Add fixed-partition `BinnedNormalObservation` for quantized measurements,
  including finite intervals and both open tails. Sampling and interval-mass
  scoring share the partition, affine parameters, masks and content identity;
  native NumPy/JAX/Torch CPU checks cover independent probability references,
  extreme/narrow intervals, latent gradients, addressed replay and JAX JIT/vmap.
  Per-cell partitions, correlated errors and explicit curvature remain outside
  this partial implementation of observation issue #6.

- Add bounded single-device CUDA execution to the native masked-cohort NPE
  adapter. CUDA device identity is part of immutable settings and provenance;
  the implicit CPU default preserves existing artifact identities. CPU banks
  feed native CUDA batches, addressed CPU/CUDA RNG states are restored,
  posterior draws and guarded inference snapshots remain on the declared
  device, and unavailable or ambient CUDA targets fail explicitly. Resumable
  training checkpoints remain CPU-only.

- Consume existing compiler scaling reports and engine measured sensitivities in
  scoped physical-coordinate information contexts. Add native masked Gaussian
  mean information and explicit host spectra with source/layout and rank guards;
  preserve unavailable structural statuses and separate general inference scopes.

- Add immutable calibration reading policies with a declared governing panel,
  complete fixed replicate banks, point/interval criteria, practical metric
  limits, usable floors, failure budgets and must-pass quantities. Preserve both
  readings and every failure; qualify public synthetic operating characteristics
  against independent exact finite-binomial references.

- Add explicit device-local Torch CUDA RNG lowering and float32/64 observation
  sampling while retaining CPU stream derivation and local-generator semantics.
  Publish actual A100 JAX/Torch statistical qualification with independent
  density, moment, masked/censored-gradient, replay and RNG-state checks.

### Documentation

- Reconcile the capability map with bounded hierarchies, Normal AR1, native PSIS,
  explicit refit recovery and data-dependent calibration/sensitivity.

- Add a fresh-process fixed-work NPE performance harness with explicit CPU/CUDA
  and bank-storage conditions, instrumented phase and epoch timing,
  process/device/cgroup memory records, immutable source/data identities, CPU
  resume equivalence and guarded inference replay. Its local pilot is descriptive
  and does not close cross-node, shared-storage, calibration or application
  qualification. Retain the independently reviewed 23 October workstation pilot
  as a sanitized result summary with exact raw-journal and source identities.

- Record forward/provenance, shared prior/observation, backend and scoped
  identifiability interfaces, with explicit downstream statistical-method gates.

### Fixed

- Reject scheduled state maps in `compiled_forward` instead of silently
  integrating only the continuous equations. Empty declarations and older
  compiler artifacts without events retain their existing behavior (#66).

- Prevent an unrepresentable lower Normal tail from contaminating a central
  bin's native gradient. Symmetric intervals and finite upper-boundary checks
  cover JAX/Torch at very small noise scales.

- Skip the empty first-interval scan after a single bootstrap step, allowing
  registered adapters with positive-length contracts while preserving the
  integration mesh and observation values.

- Group equal-length fixed-forward observation intervals in nested native scans,
  reducing repeated JAX tracing without stacking primal state history. Preserve
  eager kernels, meshes, checkpoint/FSAL behavior and time-dependent/vector
  output contracts; retain a complete CPU pipeline comparison with censored
  baseline attempts and distinct process/XLA memory records.

- Reject invalid rank/gate configuration before labels or statistics.
  Single-bin tests and NaN thresholds previously allowed false passes. Validate
  integer bin/power/flag counts and finite probabilities, check settings when
  reading older aggregates, and refuse nonfinite reference p-values. Share rank
  setting checks with masked summaries and normalize supported NumPy scalars.
  Valid settings, scientific defaults and inclusive failure limits are unchanged.

- Reject negative, fractional and boolean failed-replicate counts before rank
  aggregation. Rank and coverage summaries share count validation and
  normalize integer scalar counts, keeping total attempts and failure fractions
  consistent. Valid runner-produced counts and all-failed banks are unchanged.

### Added

- Shared independent prior declarations and native lowerings, seven iid
  observation laws with masks and Normal censoring, and an identified
  forward-to-measurement composition with independent channel streams. Required
  current/minimum CPU conformance checks cover densities, support, moments,
  layouts, gradients and native JAX sampling transforms.

- Identified forward protocol/callable adapter and an optional compiled fixed-step
  adapter using existing engine kernels and latent observations. Retain current
  state/FSAL plus selected outputs, with bounded setup, explicit native scan/JIT
  controls and NumPy/JAX/CPU Torch value/gradient qualification.
- Provenance schema 2 carries independently expected structural model content
  through existing banks, native fit/checkpoint/posterior and calibration/selection
  records. Preserve legacy schema-1 serialization and complete identities; refuse
  unknown schemas and model mismatches without a second artifact hierarchy.

- Native NPE training checkpoints and borrowed CPU float32 observation banks
  Artifacts retain their explicit qualification boundary. Preserve optimizer, early-stop,
  split, loss and RNG state before native best-weight restoration, with complete
  bank/runtime/provenance guards and atomic writes. Keep native optimization and
  parameter standardization; the latter still materializes training theta rows.
  Qualify the private sbi 0.27.0 boundary with exact uninterrupted/resumed native
  comparisons, interruption, early stopping, memory-map storage and separate
  process examples on current/minimum Torch. No scientific defaults change.

- Masked-unit SBC on the existing runner: fixed complete ID banks, explicit
  masks and strata, guarded parallel/shard resume, missing/failed denominators and
  raw posterior/prior/baseline width comparisons. Baselines use separate provenance
  and estimator streams; unavailable comparisons preserve the reporting fit's
  calibration result. Retain native adequacy evidence and undefined width ratios.
  Add an underpowered analytic table example and required current/minimum-study
  qualification. Scientific informativeness thresholds remain project policies.

- Fixed-coverage family planning through SciPy binomial tails: explicit
  inclusive rules, marginal rejection probabilities, family bounds without an
  independence assumption, and exhaustive sizing with an explicit false-failure
  target/budget. Qualify Gaussian and randomized point-mass references and retain
  unavailable plans. No universal replicate budget or general gate certification.
- Optional TARP reference curves, with explicit coordinate/reference-point
  definitions, complete planned row IDs, counted nonfinite/inadequate inputs,
  unavailable ties/errors, provenance and input/source/version identities. Restore
  the reference's NumPy global RNG side effect and declare its missing imports.
  Add executable tables/vector figures and required current/minimum qualification.

- Optional named rank-normalized R-hat and absolute bulk/tail ESS through ArviZ
  Stats. Preserve original chain/draw/event coordinates, explicit reported
  quantity definitions, all unavailable/undefined elements, dependency versions,
  adapter source and host-input digests. Add a tabulated analytic example and
  required current/minimum-reference and actual native-posterior qualification.
  No scientific thresholds or adequacy decisions are introduced; native NumPyro
  classic diagnostics remain unchanged.

- Immutable scalar Gate/GateSet/GateRecord contracts, also exported from
  `calibrate`: criteria saved before a seeded callback, checked evidence context,
  separate adequacy and decision outcomes, unavailable values, guarded JSON
  replay and prospective amendments retaining prior identity and seen evidence.
  Existing rank-gate behavior and consumer thresholds remain unchanged.

- Central-interval coverage summaries with marginal Wilson intervals delegated
  to trade-study. Reports retain successful and total attempt counts,
  failures and conditioning. The required study job checks Gaussian, biased,
  overconfident and point-mass posterior references. TARP and calibration-gate
  power qualification remain planned.

### Documentation

- Replace issue and pull-request breadcrumbs in guides and API docstrings with
  current behavior, named interfaces and explicit limitations.

- Scope distribution summaries to implemented fitting, calibration and design
  interfaces. Retain the unreleased pre-alpha development stage.

- Edit package and provider introductions for plain language. Label development
  principles separately from implemented features and remove claims that the
  planned statistical interfaces are already complete.

- Illustrate the exact-normal SBC fixture with posterior/reference and rank
  figures, a generated failure/resume ledger and retained plotted inputs.
  Keep the 64-replicate bank explicitly underpowered and check source/data/export
  identity in the required study job, with plotting outside the core.

- Document implemented versus planned capabilities; add a runnable exact-normal
  SBC/resume example, public API doctests and required optional example checks.
  These changes do not alter runtime APIs or dependencies.

- Replace the GPL inference-provider scaffold with registered `op_infer` process
  steps for SBC, fixed-bank design execution and provenance-checked calibration
  reports. Project factories own system/engine bindings and callbacks.
  The study extra installs trade-study's native parallel dependency for `n_jobs`.
  Dry runs do not import factories or write artifacts; calibration requires the
  complete prespecified ID bank. Qualify source and clean installed wheels on
  public flepimop2 0.3.0 and immutable merged upstream main. Nonserializable design
  diagnostics now produce counted failed records instead of aborting a bank.

- Add a bounded DesignStudy execution/summary API over optional trade-study:
  shared full cohorts across nested designs, separate parameter/simulation keys,
  design-aware refits, declared held-out targets, per-unit paired contrasts and a
  fixed three-way reading rule. Complete planned cohort denominators include
  failed/missing/gated trials; results carry cost and marginal Wilson intervals.
  Immutable provenance/gate contracts guard shard replay. Raises study extra to
  trade-study >=0.4 for its interval implementation. General LOO/PSIS, automatic
  gate certification, precision sizing and EVSI remain planned.

- Add a bounded SBC execution runner on optional trade-study: stable
  replicate identities and separate parameter/simulation/reporting-estimator/rank
  streams, immutable provenance/observed-data contracts, guarded shard resume,
  counted simulation/fit failures, contraction and retained fit diagnostics.
  MCMC fits require declared adequacy and ESS thinning; this does not implement
  an adequacy diagnostic. Existing rank-file readers remain compatible with
  optional `_meta` records. Required current/minimum-study CI exercises a
  calibrated-by-construction bank, replay, failure accounting and ESS bookkeeping.

- Add a bounded optional native sbi NPE adapter: mean/count set embeddings
  with per-cohort all-NaN absence and training-only removal, no dropped simulation
  rows, guarded equal-weight seed ensembles and named latent/parameter draws.
  Single-round CPU float32 fitting requires full-real parameter support for direct
  estimator sampling. Tensor-only atomic snapshots check independent provenance,
  installed versions, architecture/settings and weight integrity. Native current/
  minimum sbi/Torch CI exercises real fits, count/gradient semantics, global RNG
  restoration and exact snapshot replay. Calibration gates remain separate.

- Add rank-based SBC aggregation in `op_infer.calibrate`: ordinary and
  randomized-rank PIT, Benjamini-Hochberg multiplicity across estimands, a power
  floor with an "underpowered pass" label, failed-replicate accounting, contraction,
  the simulated-differs-from-observed assertion, atomic per-replicate JSON writing
  and a `python -m op_infer.calibrate aggregate` gate. The replicate schema is shared
  across estimator adapters. Adds `scipy` as a core dependency. Coverage/Wilson, TARP and general `Gate` records remain planned at this increment.
- Add a bounded optional native NumPyro NUTS fitting adapter: shared
  native posteriors, complete coordinate layouts, settings/RNG/version/precision
  provenance checks and retained native fit objects. Keep sampled diagnostics,
  per-fit classic split R-hat/ESS, divergence/nonfinite counts and unavailable
  outcomes distinct from adequacy gates. Add an analytic Gaussian example and
  current/minimum CPU qualification. SVI and predictive/report integration remain open.
- Keep strict typing compatible with the declared NumPy 2.0 floor, using
  portable masked-array checks, typed quadrature boundaries and full dictionary RNG
  state snapshots. Add a minimum-core CI job without relaxing strict type checks.
- Add versioned replayable seed/stream/index addresses and default parameter/simulation
  separation. Wrap SeedSequence/PCG64DXSM, lazy explicit typed Threefry JAX keys
  and local Torch CPU generator banks. Refuse effective 32-bit Torch seed collisions;
  qualify native replay, JIT/vmap, bank ordering and untouched global state in CPU CI.
  Priors, observations, estimators, GPU RNG and consumer migrations remain planned.
- Require netCDF4 >=1.7.2 in the optional ArviZ extra and qualify its minimum I/O
  dependencies in CI. The previously permitted 1.6.5 wheel cannot import
  against the package's NumPy 2 core requirement.
- Add native coordinate-aware posterior containers with explicit chain/seed semantics, sampled
  diagnostics and per-unit log likelihoods, reusing complete shared provenance. Add optional
  guarded ArviZ 1.x DataTree/netCDF snapshots, array integrity checks and explicit host transfer.
  Qualify real round trips at both supported Python endpoints and native JAX/Torch graph retention.
  No inference sampler, automatic adequacy certification, authenticated artifact publication or
  shard merger is introduced; remaining artifact contracts stay planned.
- Add immutable, versioned provenance/likelihood-target/numerical execution references and a guarded
  provenance JSON loader, shared by forward output references (the shared provenance foundation). Keep seven
  error/uncertainty sources and derivative/geometry scope distinct. Add a bounded optional op_engine
  RK4 likelihood/gradient refinement qualification on NumPy, JAX JIT and Torch, with a dedicated CPU CI
  job. General adaptive/spatial inference, full artifact loading and shard merging
  remain planned; no universal accuracy or gradient-portability claim is made.
- Define the likelihood-target and adequacy contract before inference adapters: distinguish analytic,
  deterministic, frozen-random and augmented targets; require auxiliary-state qualification, explicit
  approximation provenance, preserved importance-estimate failures and counted unit populations. Add a
  dated design amendment and independent synthetic hierarchical numerical qualification tests. Runtime
  adapters, posterior records and diagnostic policies remain planned.
- Package scaffold: MIT core with planned modules (no public API), GPL flepimop2 provider scaffold, design
  proposal, CI, docs skeleton.
