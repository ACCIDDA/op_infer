# Bounded multistart proposal construction

Use `laplace.fit_laplace_multistart` when a development design supplies several
plausible starts. It runs the existing native SciPy local constructor, retains
all outcomes, and returns normalized local Gaussian components. It does not
generate starts or establish that every important mode has been found.

The interface requires a negative log target, its gradient and Hessian in one
declared coordinate/base measure. Include the target's mass, transformations and
Jacobians in those callbacks. Search bounds constrain optimization; they do not
truncate the full-space Gaussian proposals or redefine the integration target.
See [the local construction contract](unit-integration.md) and the
[complete evidence workflow](evidence-integration-workflow.md).

## Declare construction before evaluation

1. Choose starts from caller-owned development information and freeze their order,
   search box, work limit, derivative identity and separation distance.
2. Run `fit_laplace_multistart` in a fresh evidence directory. It writes every
   planned start before callbacks and retains each local optimizer/geometry record.
3. In start order, retain a successful candidate unless its Euclidean distance
   from a retained mode is at most the declared separation. This greedy rule is
   order-dependent and non-transitive. Distances depend on the declared coordinates;
   they are not statistical tests that two modes are equivalent.
4. Compose returned components and construction records with a separately
   qualified defensive component using `FrozenImportanceMixture`. Freeze mixture
   weights and support decisions before drawing independent evaluation banks.

Failed searches, non-positive curvature, excluded duplicates and their costs stay
in history. An empty component result is possible. Unexpected callback, loading
or postprocessing faults propagate with completed, interrupted and unstarted
attempts retained. Masked and complex search inputs, objective values and gradients
are refused before native conversion. Invalid Hessians remain failed attempts with
their original values and masks retained. No retry,
jitter, covariance clipping or projected-gradient success is silently substituted.

## Read the manufactured controls

The three targets below have centers at −4, 1 and 5. Their analytic integrals on
the whole real line are one. The rows change component masses and widths:
equal separated modes; unequal masses; and an unequal target with a narrow third
mode. Full construction declares all three starts, plus one duplicate. The
missed-mode construction omits the third start. Both add a normalized Student-t
component with mass 0.001; all proposal densities remain positive on the real line.

![Three rows show each known target and the full versus missed-mode whole-mixture proposals. The paired panels show all eight independent raw integral estimates. Missed-mode estimates often fall below one; a rare large estimate in the narrow-mode panel does not repair its failed known-mode control.](assets/multistart-proposals/figure.svg)

**Figure.** Left: normalized target and whole-mixture proposal densities. Right:
all eight independent iid evaluation banks for each fixed construction, each
with 2,048 planned draws. Markers distinguish the two constructions; the dashed
horizontal reference is the analytic integral. Each row has its own vertical
scale. The known-mode control matches retained locations to these declared
centers within 0.2, solely for these manufactured cases. Orange panels fail that
control even when all local optimizers converge. No panel establishes application
adequacy, global discovery or a confidence interval from eight banks.

--8<-- "docs/assets/multistart-proposals/summary.txt"

A missing local component is not a support hole here: the Gaussians and defensive
Student-t have full support. The raw importance formula still uses the complete
normalized mixture. The observed missed-mode errors and variability illustrate
poor allocation of proposal mass; they are not a claim that these full-support
estimators are mathematically biased. A lucky defensive draw, or a mean near the
truth, does not establish reliable coverage of important regions.

The table's construction seconds include unsuccessful/excluded local work and
orchestration through the recorded boundary. They exclude imports and the final
cost-receipt write. These are recorded in-process CPU observations, not a speed
comparison or an end-to-end campaign cost. Separate construction, evaluation and
whole-policy resource comparisons are required before selecting a method.

The same executable retains a numerical refusal and a converged saddle in a
four-start double-well control: two starts fail and two produce components.
Those failed starts are not removed from the denominator. The full example
freezes six panels and 48 evaluation banks up front. Expected numerical failures
remain failed and later planned banks continue; programming faults propagate
with unstarted work explicitly visible.

## Reproduce and inspect

From a development checkout with the study extra:

```bash
uv run --extra study python examples/multistart_proposals.py /tmp/my-new-multistart-run
uv run python examples/illustrate_multistart.py --check
```

The first command requires a fresh path and writes source/runtime receipts,
construction plans, complete attempt ledgers, raw nodes, target/proposal values,
weights and a report. Replicate streams are independent within each panel;
scenarios deliberately share common random numbers. They must not be pooled as
independent experiments across rows.

The second command checks the committed illustrated bank without a plotting
dependency. It independently reconstructs target and whole-mixture densities at
both raw nodes and plotted grid points, checks raw estimates, panel registries
and source/export hashes. Rendering uses optional Matplotlib:

```bash
uv run --with matplotlib==3.11.2 python examples/illustrate_multistart.py
```

To replace the illustrated native bank, first generate a new run from the current
producer/constructor sources, replace its six `plot-inputs.npz` files and native
receipts under `docs/assets/multistart-proposals/`, then render and check. Keep the
full original failed/successful run separately. Download the
[vector PDF](assets/multistart-proposals/figure.pdf),
[plotted values](assets/multistart-proposals/data.json),
[native report](assets/multistart-proposals/native-report.json) and
[upfront plan](assets/multistart-proposals/native-plan.json).

For a new target, mode search, support/defensive mass, proposal fitting and the
required integration precision remain caller responsibilities. Fit geometry or
weights using development information only; assess the frozen result on fresh
banks and repeat construction when measuring the reliability of the whole policy.
