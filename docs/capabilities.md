# Implemented capabilities and executable examples

`op_infer` is pre-alpha; core and provider release metadata is 0.0.4. The architecture note describes the
intended statistical layer; the table below describes the implementation.
Adapters wrap native libraries and the `study` extra delegates orchestration to
trade-study. No sampler, scoring-rule library or executor is reimplemented here.

| Capability | Available implementation | Boundary |
| --- | --- | --- |
| Provenance and forward artifacts | `ArtifactReference`, `Provenance`, target/numerical references, `ForwardRunReference` | Content identity and guarded loading; metadata alone is not numerical qualification. |
| Verified posterior shards | `adapters.posterior_store.PosteriorStorePlan`, `PosteriorStore`, `iter_posterior_shards`, `resolve_artifact` | [Bounded host snapshots](posterior-shards.md), independent plan/layout/completion identity, explicit availability closure, complete range guards and Linux ext4 publication/recovery. No concatenation, sampler restart or automatic adequacy decision. |
| Durable native restart | `adapters.numpyro_resumable.fit_nuts_resumable`, `resumable_store.ResumableStorePlan`, `iter_resumable_shards` | [Separate schema2 CPU continuation](numpyro-restart.md), exact native runtime/source and full typed state, coupled commit recovery and bounded allocation. No automatic retry, cross-version portability or adequacy decision. Finite process-crash qualification is separate from manufactured CI controls. |
| Identified forward models | `ForwardModel`, `CallableForward`, `ForwardDesign`, optional `adapters.op.compiled_forward` and opt-in `compiled_forward_checked`, with static or dynamic (`DynamicFixedForwardSettings`) output times | [Forward models](forward-models.md); schema-2 structural provenance, qualified fixed explicit CPU subset and observation-only retention. Checked-stage flags require a newer separately qualified OP Engine revision than the current `op` extra floor. Legacy schema-1 identities remain unchanged. |
| Channels per unit | `CohortLayout`, `ChannelRecords`, `UnitCohort`, `UnitTimes` | [Ragged channel alignment](unit-channels.md), per-channel masks and cell data, shared per-unit grids and masked NPE features. Native NUTS and NPE share one synthetic declaration; this does not establish calibration. |
| Statistical priors and observations | `JointPrior`, five scalar prior families, `IIDObservation`, `BinnedNormalObservation`, `CensoredNormalObservation`, `CensoredStudentTObservation`, `MultinomialObservation`, `StatisticalModel` | [Shared statistical models](statistical-models.md); independent fixed-shaped priors, seven iid observation laws, Normal clipping/censoring, fixed-partition Normal interval codes, per-cell mixed exact/left/right/interval-censored Normal reports with explicit status (direct or channel-routed scoring; channel simulation is refused) and an optional traced scale, the same reports for Student-t readings with fixed degrees of freedom, and vectors of category counts with optional overdispersion, with NumPy/JAX/Torch CPU scoring. [Scoped CUDA qualification](cuda-qualification.md) covers the earlier families, not the binned, per-cell censored or multinomial laws. Arbitrary dependence and transform catalogs remain planned; the bounded hierarchy and Normal AR1 interfaces are listed separately below. |
| Structural/local information interoperability | `ScalingAssessment`, `StructuralAssessment`, `InformationContext`, native Gaussian mean information and optional engine adapters | [Scoped reports](identifiability.md); physical coordinates, fixed independent Gaussian variance, explicit initial/measurement derivatives and local spectra. Exact local identifiability of rational op_system models, and global identifiability by StructuralIdentifiability.jl with time and memory limits. Other models and posterior geometry remain separate. |
| Fixed-forward execution baseline | Grouped observation-interval scans and a fresh-process CPU pipeline harness | [Pipeline measurements](pipeline-performance.md); 60 successful grouped workers, separate compilation/warm/process/XLA memory, retained baseline censoring; no training/GPU claim. |
| Native posterior containers | Named dimensions/coordinates, separate chain/seed semantics | [Posteriors](posteriors.md); optional `arviz` adds guarded ArviZ 1.x/netCDF snapshots. |
| Random streams | `RandomKey`, `SimulationStreams`, native NumPy and optional JAX/Torch lowering | [Streams](random-streams.md); task addresses separate parameter and simulation randomness. |
| Raw per-unit importance integration | `integration.integrate_unit_importance`, `evaluate_importance_nodes`, frozen defensive mixtures and retained results | [Unit control](unit-integration.md); NumPy CPU raw mixture weights, explicit failures and independent multimodal references. [Retained bounded multistart construction](multistart-proposals.md), native local Laplace construction and development-bank cross-entropy weight fitting are separate qualified operations; no mode-coverage or adequacy verdict. |
| Paired integration precision/cost | `integration_study.assess_integration_pair` with complete attempt/cost records | [Unit control](unit-integration.md); native trade-study paired intervals, separate complete-evaluation spread, full planned failures and measured/unknown costs. Conditional fixed-proposal summaries do not certify precision or finite variance. |
| Bounded hierarchical declarations | `hierarchy.NormalHierarchy`, `hierarchy.CorrelatedNormalHierarchy`, `population_indicator_mean` | [Non-centred Normal/log-normal effects](hierarchical-priors.md), independent or correlated with an LKJ prior, native two-level fit/SBC controls and population observables; caller-owned likelihoods and explicit coordinate measures. [Synthetic qualification](hierarchical-qualification.md) does not certify an applied model. |
| Stationary Normal dependence | `AR1NormalObservation` | [Exact missing-gap marginals](ar1-observations.md) on a fixed time grid; other correlated and count laws are separate. |
| Unit predictive comparison | `loo.run_unit_refits`, `paired_refit_summary` | [Complete-complement refits](unit-refits.md), retained failures and actual paired finite denominators; caller-owned fitting and adequacy. |
| Native PSIS and explicit recovery | `adapters.psis.psis_unit`, `PSISRefitRecovery` | [Native importance diagnostics](psis-recovery.md); unsuccessful values remain diagnostic, and independently qualified matching refits preserve the original failure. No automatic general recovery. |
| Power-scaling sensitivity | `adapters.sensitivity.power_scaling_sensitivity` | [Native ArviZ factor perturbations](data-sensitivity.md), source-bound host arrays and independent Gaussian references; no automatic adequacy or refit rule. |
| Native NUTS | `adapters.numpyro.fit_nuts`, `NutsSettings` | `numpyro` extra; bounded CPU scope and raw diagnostics, not automatic adequacy certification. |
| Restricted synthetic native inference | `examples/run_synthetic_smoke.py`, `qualify_synthetic_smoke.py` | [Two-site reference and fixed native attempts](synthetic-native-smoke.md): explicit fresh reporting, fail-stop checked proposals, one seven-site NUTS attempt and one population NPE bank. The recorded NUTS attempt failed numerically; NPE adequacy and calibration remain unassessed. |
| Held-out synthetic orchestration | `examples/run_synthetic_heldout.py`, `qualify-synthetic-heldout` | [Fixed eight-ID SBC and bounded exchangeable new-unit projections](synthetic-heldout.md), unchanged retained NPE, explicit fresh-target derivation and failed/unrun denominators. No retraining or adequacy verdict. |
| Nonlinear synthetic ODE composition | `examples/synthetic_ode.py`, `qualify-synthetic-ode` | [Independent deterministic controls](synthetic-ode-controls.md): hierarchy, fitted origin, ragged/repeated channel times, explicit censor statuses and fixed-step values/gradients. No fitting or calibration in this command. |
| Named MCMC diagnostics | `adapters.arviz.diagnose_mcmc`, `MCMCDiagnostics` | `diagnostics` extra; [rank R-hat and absolute bulk/tail ESS](mcmc-diagnostics.md), original axes and unavailable elements retained; no adequacy thresholds. |
| Masked-cohort NPE | `adapters.sbi`, `NpeSettings`, `NpeEnsemble`, guarded native save/load | `sbi` extra; CPU or one explicit CUDA device, declared masks/counts, full real-vector support; see [NPE](sbi-npe.md). |
| Large NPE banks and training resume | `fit_npe` borrowed-bank/checkpoint options | Borrowed CPU banks can feed CPU or single-device CUDA training at the qualified sbi 0.27.0/0.28.0 CPU boundaries (CUDA retains separate qualification). Resumable training checkpoints remain CPU-only and retain exact bank/runtime guards. |
| Fixed-work NPE profiling | `examples/benchmark_npe_pipeline.py` | Fresh-process CPU/CUDA, storage, phase, memory and CPU-resume records for a bounded synthetic pilot; descriptive evidence only, with cross-node/shared-storage work still open. |
| Seeded criteria | `gates.Gate`, `GateSet`, `GateRecord` (also in `calibrate`) | [Saved gate records](gates.md): adequacy versus decision criteria, upstream preconditions, context checks, seeded callbacks and amendment disclosures. |
| Calibration readings | `readings.CalibrationPolicy`, `CalibrationEvidence`, `CalibrationRecord` | [Saved policies](calibration-readings.md): fixed cohorts, point/interval panels, usable floors, failure budgets and required quantities. |
| Coverage summaries | `calibrate.coverage_summary` | `study` extra; central-interval coverage, marginal Wilson intervals and explicit failed-attempt counts. |
| Coverage-rule planning | `CoverageRule`, `coverage_operating_characteristics`, `plan_coverage_replicates` | [Coverage planning](coverage-planning.md); fixed successful bank, inclusive bounds and a conservative union bound over the full supplied family. |
| TARP curves | `adapters.tarp.tarp_coverage` | `tarp` extra; [reference curves](coverage-planning.md) with explicit points/coordinates, retained row failures and no automatic gate reading. |
| Rank calibration | `calibrate.pit`, `aggregate`, `gate`, rank artifacts | [Calibration](calibration.md): atom-aware ranks, multiplicity, power floors, failure accounting and contraction. |
| Fixed-bank SBC execution | `sbc.run_sbc`, `SBCEstimand`, `SBCDataQuantity`, `SBCFit` | `study` extra; [runner](sbc-runner.md), stable IDs, guarded resume, retained failures and [data-dependent quantities](data-sensitivity.md). |
| Robustness under a perturbed generator | `stress.StressSpec`, `stress.stress_verdict`, `run_sbc(..., stress=)` | `study` extra; [runner](sbc-runner.md#robustness-under-a-perturbed-generator): paired control bank, Wilson coverage, counted failures, caller-supplied floor and drop; a robustness reading, not calibration. |
| Monte Carlo stability audit | `audit.audit_sample`, `stability_estimate`, `stability_label` | [Stability audit](stability-audit.md): diagnostics-only stratified sample, shift and Monte Carlo noise of a contrast total, `stable` or `not_assessable` with caller-supplied ratios; scoring stays with the caller. |
| Three-valued paired contrast | `compare.three_valued_contrast`, `ThreeValuedContrast` | [Stability audit](stability-audit.md#reading-a-paired-contrast): separated, borderline, tied or not assessable from a caller-supplied floor and multiplicity quantile; a failed stability check is never tied. |
| Per-member ensemble calibration | `ensemble_calibration.member_calibration`, `MemberRecords` | [Per-member report](ensemble-calibration.md): member and mixture standardised-error SD, 50/90% coverage, width gap, per-replicate member disagreement, an observed-data reference comparison, rank-flag counts and validation-loss spread; descriptive, nothing gated. |
| Masked-unit SBC | `masked_sbc.MaskedSBCPlan`, `run_masked_sbc`, `summarize_masked_sbc` | `study` extra; [masked banks](masked-sbc.md), complete planned IDs, strata and independent-baseline width comparisons. No automatic informativeness verdict. |
| Held-out pipeline recovery and confusion table | `design.DesignStudy` (`summarize`, `confusion`), optional provenance-bound `DesignReadingPolicy` and `compare.paired_predictive_contrast` | `study` extra; [design studies](design-studies.md), real refits, aligned units, supplied gate evidence and fixed independent cohorts. |
| Numerical likelihood/gradient checks | Provenance records and optional synthetic reference tests | [Numerical provenance](design/numerical-provenance.md); limited to declared references/backends and tolerances. |
| flepimop2 workflows | Separate GPL `flepimop2-op_infer` process provider | Executes calibration/SBC/design plans; the MIT core never imports flepimop2. |

General parameter/transform catalogs, correlated random effects beyond the
multivariate Normal block,
non-Normal per-cell censoring, general/global mode-search
unit-integration algorithms, automatic general recovery or gate qualification, general Fisher/profile
assessments, structural identifiability of models that are not rational, other estimator adapters and EVSI remain planned.
The presence of an extra or a placeholder module is not an implemented interface.

## Run an analytic SBC bank

From a checkout:

```bash
uv sync --dev --extra study
just example-sbc /tmp/normal-sbc
just doctest
```

[`examples/normal_sbc.py`](https://github.com/ACCIDDA/op_infer/blob/main/examples/normal_sbc.py)
uses the exact posterior for `theta ~ Normal(0, 1)` with four unit-variance
observations: mean `sum(y)/5`, variance `1/5`. It draws through NumPy's native
normal generator, schedules 64 independently addressed replicates via trade-study,
records full source/estimator provenance, resumes the same bank, and aggregates
its ranks. Artifacts stay in the supplied directory. Scientific revisions require
a new directory; resume refuses changed provenance.

The result is explicitly underpowered. An unflagged demonstration is not
calibration evidence. The runner does not choose adequate replicate counts or
certify its own gate's false-failure rate. A fixed Wilson precision calculation
in trade-study addresses marginal precision, not gate power.

For native sampling, run `just example-numpyro` after installing `numpyro` and
follow the [NumPyro guide](numpyro.md). Design recovery has an independent,
executable normal-normal refit and proper held-out log-score fixture in
[`tests/test_design_study.py`](https://github.com/ACCIDDA/op_infer/blob/main/tests/test_design_study.py).
It checks separation of training/held-out data, three-way outcomes, failures and
shard replay. Its synthetic gate fixtures are not consumer calibration evidence.

For a table of named raw MCMC diagnostics, install `diagnostics` and run
`python examples/mcmc_diagnostics.py`. The [diagnostic guide](mcmc-diagnostics.md)
explains the deliberately shifted, constant and invalid quantities in that example.

## What runs automatically

`just ci` includes lint, strict typing, library doctests, tests and a strict docs
build. Public docstrings cover random keys/provenance, rank/gate bookkeeping,
estimand transformation, paired unit contrasts and adapter settings. Default
core checks do not require heavy optional fitting dependencies.

`just doctest` runs the core examples. `just qualify-study` requires trade-study
and executes the standalone SBC example test plus the runner/design tests.
CI runs that qualification at current and minimum trade-study versions. Separate
required jobs perform real NumPyro and sbi CPU fitting, native JAX/Torch checks,
ArviZ I/O and process-provider wheel tests. A skipped backend is not qualification.
`just qualify-diagnostics` requires ArviZ Stats and NumPyro and compares named
modern diagnostics with the reference library on synthetic and actual native draws.
`just qualify-coverage` requires the TARP reference, tests fixed-coverage family
planning and actual curves, and checks the generated table/figure inputs and exports.

Keep examples executable and check an independent mathematical result. Retain
provenance, failed attempts, masks, independent units and stage names in examples
as in production workflows. Run `just ci` before a PR.

### Unit predictive refits

[Caller-owned unit refits](unit-refits.md) retain plans, outcomes and failed
attempts for each complete training complement. Paired summaries delegate
resampling to trade-study and report their conditional denominator.
[Native PSIS and explicit recovery](psis-recovery.md) retain unsuccessful attempts
beside independently qualified complement fits. General automatic recovery remains
separate. `just qualify-unit-refits` checks the
synthetic analytic Gaussian example with native predictive CRPS scoring.

### Learning and directional reports

[Scoped reporting](calibration-reporting.md) adds sample-variance reduction,
failure-aware selected-trial Type S/M summaries, and fixed-grid simulated
simultaneous ECDF differences for continuous PITs or finite uniform rank support.
Existing SD-ratio contraction, BH tests and gate artifacts retain their meanings.
`just qualify-reporting` checks independent analytic and ArviZ references.

Portable non-centred random effects and iid population-indicator estimates are
described in [hierarchical priors](hierarchical-priors.md). Their [native two-level qualification](hierarchical-qualification.md) includes
independent references and a fixed synthetic SBC bank; declarations alone do
not establish posterior calibration for an applied model.

[Normal AR(1) observations](ar1-observations.md) use stationary residuals on a
fixed time grid, exact missing-gap marginals and the existing native Normal RNG
policy. Native censoring scores and curvature have independent
[moment references](censoring-curvature.md). Other correlated laws remain planned.

See [synthetic hierarchical qualification](hierarchical-qualification.md) for
native two-level fitting/SBC, independent references and one-versus-two survey
examples with retained numerical and Monte Carlo diagnostics.
See [data-dependent calibration and power sensitivity](data-sensitivity.md) for
likelihood-based rank controls and native power-scaling diagnostics.

See the [static physical-field qualification](static-field-qualification.md) for
frozen nonuniform meshes, common physical priors and likelihood/gradient refinement.

See [native PSIS and independent recovery](psis-recovery.md) for unit-wise
importance diagnostics and failure-preserving qualified refits.

The [development geometry vignette](development-geometry.md) compares native
weight-only and bounded diagonal Gaussian geometry fits on retained development
banks, including fixed-work refusals and independent missed-mode/heavy-tail controls.

## Strict Array API conformance slice

`just qualify-strict` installs a pinned test-only dependency and requires ten
CPU cases without skips. Under standard revisions 2024.12 and 2025.12, with
optional extensions, boolean indexing and data-dependent shapes disabled,
float32/float64 controls check masked Gaussian mean-information calculations
and native posterior/log-weight payload retention. Independent weighted-design
values check information; a missing NaN row must not contaminate it. Posterior
construction retains native payload identity and nonfinite cells.

Native prior/observation distributions and RNG remain qualified only through
NumPy/SciPy, JAX/NumPyro and Torch. The strict slice explicitly checks their
refusal on an unqualified namespace. It adds no sampler, distribution backend,
AD, tracing, device or whole-package qualification.
