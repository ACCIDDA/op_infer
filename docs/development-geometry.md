# Fit proposal geometry on development data

A proposal can have sensible mixture weights and still put its components in the
wrong places or give them unsuitable widths. This vignette compares fixed
geometry, weight-only cross-entropy fitting, and two fits that also move Gaussian
locations and diagonal scales. It uses existing native SciPy optimization and
normalized probability laws. The defensive component remains fixed.

The question is whether a frozen development fit improves these small known
integrals on **fresh evaluation draws**. A successful optimizer is a construction
outcome; it does not establish unseen-mode coverage, finite variance or reliable
application integration. Start with [retained multistart construction](multistart-proposals.md)
when plausible local components must first be constructed.

## Freeze the bank, support and work limits

The executable freezes four targets, four policies and all 64 evaluation banks
before callbacks. Each target has one independently generated development bank
of 1,000 draws. All fitted policies use that same bank. Each frozen proposal then
receives four new independent iid banks of 2,048 draws. Different policy addresses
produce independent evaluation streams; fitting never uses those outcomes.

| Target | Mathematical control | Deliberate limitation |
| --- | --- | --- |
| Normal(1.5, 0.6²) | Integral one; known location and scale | The initial local Gaussian is Normal(0, 2²). |
| Unequal two-mode Normal mixture | Masses 0.3/0.7, means −3/3 and scales 0.5/1 | Local components initially have means −2/2 and scales 1.2. |
| Narrow missed mode | Masses 0.9/0.1 at −2/5, scales 0.5/0.12 | The single fitted local mean is bounded above by zero. The fixed defensive Normal is the only coverage near the omitted mode. |
| Standard Cauchy | Integral one; independently known heavy tails | Every proposal component, including the defense, is Gaussian. The importance second moment is infinite. |

Geometry fits have at most 100 SLSQP iterations and 800 objective calls, including
the initial objective. Weight-only fitting has its existing 100-iteration native
limit and retains its actual evaluation count. Gaussian scales lie in [0.15, 4].
Positive weight floors and finite location bounds are declared before fitting.
The illustrated defense floors are 0.0625 for three controls and 0.0078125
for the missed-mode control; local-component floors are 0.0009765625. These
values are exactly representable in binary. A native result even one floating-point
step below a floor is retained as failed, without rounding it into success.
No covariance jitter, clipping, automatic restart or adaptive Monte Carlo stopping
is supplied. A complete failed fit yields no replacement mixture; its evaluation
banks remain explicitly blocked and later planned policies continue.

## Keep the original sampling law in the objective

Denote the retained development proposal by \(q_0\), the target by \(f\), and a
candidate whole-mixture density by \(q_\eta\). Every candidate includes the fixed
defense with a positive floor. Cross entropy minimizes

\[
-\sum_i a_i\log q_\eta(x_i),\qquad
 a_i=\frac{\exp(\log f(x_i)-\log q_0(x_i)-m)}
 {\sum_j\exp(\log f(x_j)-\log q_0(x_j)-m)},
\]

where \(m\) is the maximum retained log ratio. Explicit shifted normalization
preserves unit total weight under a large common log-target offset. Positive
contributions that underflow remain an unreadable fit, rather than being silently
removed. Zero mathematical target values remain recorded bank rows.

The second objective minimizes the finite-bank log second moment

\[
\log\left\{\frac1N\sum_i
\frac{f(x_i)^2}{q_0(x_i)q_\eta(x_i)}\right\}.
\]

Its implementation subtracts twice the maximum log target as a constant before
optimization. The receipt records that additive log offset separately. Neither
objective substitutes the candidate proposal for the original development law.
No nodes or target values are recomputed under a different sampling history.
The current defensive callback is checked against its retained bank values;
this finite-bank check does not authenticate arbitrary callbacks elsewhere.

## Read all the fresh evaluations

![Four rows compare known target densities and the four frozen proposals. The adjacent panels show every one of the four fresh integral estimates per policy, including unstable missed-mode estimates and the inadequate Cauchy-tail control.](assets/development-geometry/figure.svg)

**Figure.** Density curves and grid coordinates are rounded to twelve decimal
places for portable rendering; all raw-bank checks use unrounded values.
Left: normalized targets and complete mixture densities on the plotted
window [−10, 10]. The Cauchy row uses a logarithmic density axis; this finite window
does not truncate any target or proposal. Line styles distinguish policies.
Right: all four independently addressed evaluation banks per frozen proposal,
with markers distinguishing policies and the analytic integral one as a dashed
reference. Each row has its own vertical scale. These are raw estimates, not
confidence intervals or a powered efficiency ranking.

The Normal and unequal-mixture panels illustrate useful geometry adjustments.
The narrow omitted mode remains a failed known-mode control, even when a rare
draw brings an estimate near one. The Cauchy row is a stronger tail warning:
a finite Gaussian mixture decays exponentially in \(x^2\), while the squared
Cauchy density decays as \(x^{-4}\). Therefore \(\int f^2/q\) diverges. A finite
bank and a converged finite-bank objective cannot repair that fact. All panels
keep application adequacy unadmitted.

--8<-- "docs/assets/development-geometry/summary.txt"

Fit seconds include the unsuccessful work if a fit fails. Evaluation seconds
include drawing and retaining all planned evaluation banks. Shared initial-model
and development-bank costs are listed separately in the
[campaign receipt](assets/development-geometry/native-result.json), together with
an overall measured campaign duration. Imports and the final receipt write are
excluded. Do not sum shared costs once per policy and call that an observed
campaign total. Equal final sample counts do **not** make these policies a
matched-total-cost experiment. Whole-policy comparisons must repeat development
and construction across independent outer replicates with prospectively frozen
total resources; inner replicates here assess only these fixed fits.

## Reproduce, inspect and adapt

From a checkout with the study extra, use a fresh directory:

```bash
uv run --extra study python examples/development_geometry.py NEW-geometry-run
uv run python examples/illustrate_geometry.py --check
```

The first command saves the complete plan, development/fitting/evaluation ledgers,
original-bank arrays, every native objective call, raw optimizer parameters,
refusals, source/runtime identities and timing boundaries. Unexpected programming
faults retain interrupted and unstarted work, then propagate. A failed nominal
execution does not become a successful qualification because other banks finish.

The second command verifies the committed illustrated bank without Matplotlib.
It independently reconstructs all 64 raw target/whole-proposal density arrays and
importance estimates, checks complete denominators and negative-control gates,
and verifies source and export identities. To replace the illustrated bank:

```bash
uv run --with matplotlib==3.11.2 python examples/illustrate_geometry.py \
  --native-directory NEW-geometry-run
uv run python examples/illustrate_geometry.py --check
```

Download the [vector PDF](assets/development-geometry/figure.pdf),
[plotted values](assets/development-geometry/data.json) and
[complete policy report](assets/development-geometry/native-report.json).
The public `proposal_geometry.fit_mixture_geometry` interface currently supports
host NumPy arrays and diagonal Gaussian geometry only. General covariance
fitting, global mode discovery and application tail/support qualification remain
separate work. See the [evidence workflow](evidence-integration-workflow.md) for
target/base-measure declarations and [unit integration](unit-integration.md) for
failure-aware raw estimates and complete cost accounting.

Interrupted work retains partial elapsed cost; unstarted stages have unknown (`null`) cost rather than zero.


## Finite extreme development weights

The cross-entropy fitters retain ordinary products for normal-range weights and
use log-domain recovery for smaller weights before an accurate signed summation.
They do not require every normalized linear weight to be representable.
For example, a finite log weight of `-1000` can multiply a large finite objective
value into a representable contribution even when exponentiating that weight
alone gives zero. Raw development log weights and all rows remain retained;
normalized linear weights are a convenience artifact, not a row-selection rule.
Exact target zeros stay distinct from finite tiny contributions. The final scalar
still has floating-point range, rounding and cancellation limitations; this does
not qualify rare-tail coverage or evidence precision.


## Derivatives and retained histories

`fit_mixture_geometry(..., derivative_method="analytic")` uses analytic weight,
location and log-scale derivatives for its declared diagonal-Normal movable
components, keeping the defensive component fixed. The same finite-bank CE or
log-second-moment objective and original sampling law are used. Value/gradient
work is fused when SciPy requests both at the same point. Receipts distinguish
objective evaluations from gradient requests; the objective-call cap still
includes the initial check and every actual value evaluation. Numerical checks
on independent multidimensional objectives cover all coordinates.

An explicit `derivative_method="finite_difference"` retains SciPy's numerical
route. At extreme permitted geometries, a finite scalar objective can coexist
with unrepresentable binary64 analytic scores. That is a retained numerical
refusal, with its attempted value, parameters and gradient error recorded; it
never triggers an automatic fallback or unrecorded retry. Callers must declare
an alternative method prospectively. Neither method guarantees convergence.

Live candidate history is newline-delimited JSON in `calls.jsonl` (format v1),
appended, flushed and fsynced once per complete record. Terminal outcomes also
produce the compatible `calls.json` array. This avoids rewriting every earlier
record on each evaluation. After abrupt termination, retain a partial trailing
line as evidence; preceding newline-terminated records are complete. An
interruption may leave no final snapshot. No loader should turn an incomplete
campaign into a successful fit. Artifact errors propagate.

For a declared-method comparison using the same manufactured plan and seed
recipe, run the example into separate fresh directories:

```bash
uv run --no-sync python examples/development_geometry.py NEW-analytic --derivative-method analytic
uv run --no-sync python examples/development_geometry.py NEW-numerical --derivative-method finite_difference
```

Both runs retain full construction/evaluation costs and every failed attempt.
Different optimizer trajectories need not have identical counts or endpoints;
call reduction alone does not establish wall-time or statistical superiority.

One retained manufactured comparison of the four scenarios (eight geometry fits,
identical declared seeds/bounds/caps) produced the following observed costs:

| Declared derivative method | Objective calls | Geometry construction (s) | Whole campaign (s) |
|---|---:|---:|---:|
| Analytic | 106 | 0.878 | 2.458 |
| Finite difference | 523 | 1.822 | 3.241 |

The [source/runtime-bound comparison record](assets/development-geometry/native-derivative-comparison.json)
retains every scenario/policy construction cost, source identity and report digest.
These are single executions, not a repeated matched-resource benchmark or a
speed guarantee. Both use incremental histories; this comparison does not isolate
history I/O savings from derivative savings. The heavy-tail negative control
continues to fail second-moment qualification despite finite fitted-bank outcomes.

A separate fixed-record persistence microbenchmark isolates serialization and
file-write work without a fit or target call:

```bash
uv run --no-sync python examples/geometry_history_cost.py NEW-history-cost
```

The retained [history comparison](assets/development-geometry/native-history-comparison.json)
uses identical synthetic 23-parameter/23-gradient records. For 100/200/400 records,
append plus final snapshot serializes 0.092/0.183/0.367 MB, versus 3.10/12.34/49.24 MB
for complete prefix rewrites. These count bytes supplied to file writes, not
physical device traffic. Appends fsync every completed record; legacy prefix
writes only close the file. Thus small-case elapsed time can be worse despite
linear byte growth; the 400-record execution measured 0.659 s versus 1.007 s. Single
runs on one filesystem do not characterize latency distributions or guarantee a
speedup. All per-size times, byte counts and benchmark source identity remain.
