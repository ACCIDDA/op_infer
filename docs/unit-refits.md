# Leave-one-unit-out refits

`op_infer.loo.run_unit_refits` implements the complement-refit portion of
[#19](https://github.com/ACCIDDA/op_infer/issues/19). Supply complete independent
units or clusters, their content references, model and predictive-target
identities, an execution reference and an explicit `RandomKey`. The execution
reference must identify callback source, dependency versions and fitting/scoring
settings. These are caller declarations, not automatic inspection of closures.

For each held-out unit, the executor passes only its complement to the fit
callback. The caller must reconstruct preprocessing, individual latent structure
and training-derived quantities from that complement. A callback can use an
existing native estimator or exact model-specific conditioning; this module does
not implement a sampler. Save each native fit before returning its artifact
reference. Adequacy is an explicit caller decision, not inferred from a finite
score. The scoring callback receives that fit, the complete held-out unit and a
separate addressed RNG. Delegate proper scoring to established libraries, such
as trade-study. Larger returned scores must mean better predictions.

One directory is a single-writer, immutable attempt bank. Its manifest fixes unit
order and identities, execution settings, model, target and root random address.
Every result retains the complementary training IDs, fit reference and status.
A plan is saved before invoking a callback. Only caller-classified
`LOOFailureError` failures are caught; unexpected programming faults propagate,
with the plan and completed results retained. A declared inadequate fit is not
scored. Nonfinite scores are retained as nonfinite outcomes, without a fabricated
usable value. Resume reuses stored results, including failures; use a new
attempt directory and random address for a retry and preserve earlier attempts.
The executor checks declarations, not that data bytes match caller-provided
hashes or that an external native fit remains available.

`paired_refit_summary` aligns the complete planned bank on both sides and requires
a matching complete-dataset identity, even when unit names agree. It reports
failed, inadequate and nonfinite counts separately by side, excluded unit IDs,
and the actual denominator and IDs of units adequately scored on both sides.
Its mean difference is conditional on that subset. It is not a recovered
whole-population score. Fewer than two paired units yields `not_assessable`.

Paired bootstrap intervals delegate to trade-study. Declare the confidence,
resample count and practical difference threshold before scoring. An interval
wholly above the positive threshold favors the left model; one wholly below its
negative favors the right; otherwise the reading is inconclusive. LOO training
sets overlap, so this unit bootstrap is descriptive and is not an exact testing
level or independent-cohort recovery guarantee. Qualify scientific comparisons
using independent datasets and their actual selection/fitting procedure.

## Synthetic control

After installing the study extra and `scoringrules`, run:

```sh
just qualify-unit-refits
uv run --no-sync python examples/unit_refits.py /tmp/unit-refits-example
```

The example conditions a Gaussian mean analytically on each training complement,
saves the exact posterior parameters, draws a finite predictive ensemble and
scores negative CRPS through trade-study/scoringrules. A second Gaussian prior
provides a paired comparison. The execution reference includes example and actual refit/RNG source hashes and
versions; manifests, plans, native-fit parameter files, outcomes and summary are
retained. The test compares native ensemble scores with an independent analytic
Gaussian CRPS formula, verifies exclusion of held-out units, and exercises
failed, inadequate, nonfinite and resumed attempts. This small synthetic example
is not calibration evidence for an applied model.

Optional [native PSIS and independent recovery](psis-recovery.md) retain failed
importance diagnostics alongside separately qualified complement fits. A plain
importance number cannot erase a failed attempt. Population-marginal observables
and portable hierarchical declarations have their own qualification scopes.
