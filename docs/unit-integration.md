# Raw per-unit importance integration

`integration.integrate_unit_importance` evaluates one caller-defined integral
using a normalized proposal mixture. Every point is weighted by the density of
the whole mixture, including its component probabilities. `ImportanceProposal`
binds a sampler and log density to an explicit identity. The immutable result
retains unit, parameter, attempt, target, proposal and draw identities, a node
digest, planned/completed counts, raw Kish ESS and zero/invalid weight counts.

The caller owns the integration measure, latent prior, coordinate Jacobian,
bounds, normalized proposals and support qualification. Include each prior and
Jacobian exactly once. The integration kernel does not search or construct proposals; the separate
bounded Laplace interface below is explicit. Neither interface supplies an
automatic adequacy gate or an exact pseudo-marginal inference claim. Expected numerical
callback failures produce retained failed attempts; unexpected programming
faults propagate to the enclosing attempt ledger. Invalid weights are never
silently discarded. A finite estimate is labelled `estimated`, not adequate.

## Independent multimodal control

```shell
uv sync --dev --extra diagnostics
uv run --no-sync python examples/unit_integration.py new-unit-control
```

The example uses a scalar latent prior
`0.5*Normal(-2,0.5²) + 0.5*Normal(2,0.5²)` and conditionally independent
`Normal(z,2²)` observations. Sparse and dense units contain one and twelve fixed
observations. Integrating out the latent yields a mixture of two multivariate
Normals with covariance `4*I + 0.25*11ᵀ`. SciPy's multivariate density gives an
independent marginal reference. Adaptive scalar quadrature of the original
latent integrand, at two tolerances over the full real line, must agree within
1e-9 on the log scale. Quadrature error estimates refer to the shifted integral;
they are not log-scale or sampling uncertainty bounds.

Analytic Gaussian conditioning constructs a fixed positive-component proposal.
A second version mixes it with a broad Student-t component. Construction never
uses evaluation draws. Twenty independently addressed repetitions at each of two
budgets (200 and 4000) preserve all 160 attempts. Sparse/dense, proposal and budget
streams are distinct. Saved NPZ files contain the actual frozen evaluation nodes
and raw log weights; these reproduce each reported raw estimate exactly.
Reusing those nodes would define a fixed-random approximation, not exact inference.

The one-mode proposal can give a finite estimate and high ESS while missing
substantial mass in the other mode. The broad component improves support, but
does not itself certify accurate integration. Report errors across repetitions,
normalized-weight concentration, raw ESS and tail diagnostics together. Larger
budgets need not improve every individual estimate.

The optional diagnostic uses the native
[ArviZ statistics PSIS interface](https://python.arviz.org/projects/stats/en/stable/api/generated/arviz_stats.base.array_stats.psislw.html)
through `adapters.arviz.importance_pareto_k` to report the upper importance-weight
tail. ArviZ Stats 1.x negates its PSIS input, so this boundary passes negative
log importance weights. Fixed-quantile Pareto and bounded-uniform references
check the intended tail at the minimum and current dependency boundaries.
Earlier example tail diagnostics that passed log weights directly are superseded;
that diagnostic error did not change raw weights, estimates or ESS. Smoothed
weights are **not** used to replace the raw integral.
Undefined k remains explicitly undefined. Core outcomes and raw nodes are saved
before this diagnostic runs, so a diagnostic fault cannot erase the attempt.
A diagnostic fault is retained separately and remaining attempts continue. The
command exits unsuccessfully after the complete bank if integration or diagnostic
failures occurred. Failed/unreadable core weights are not normalized or diagnosed;
any available nodes remain retained.
Neither a finite k nor a low k proves that all modes were explored.

Plan/result records include versions, source identity, RNG addresses, domains,
proposal construction and separate construction/reference/integration/diagnostic
timings. These timings are descriptive and run alongside other host work; they
are not benchmark comparisons. Reruns require a new output directory.

## Bounded native Laplace construction

`laplace.fit_laplace_proposal` delegates bounded optimization to SciPy L-BFGS-B
and normalized Gaussian sampling/densities to SciPy. Supply the negative log
integration target and its gradient/Hessian in the same coordinates, with
explicit target, coordinate and derivative identities. The finite search box
constrains optimization; the Gaussian proposal remains normalized over all real
coordinates. Search bounds never silently truncate the integration domain.

Each fresh attempt directory receives its plan before callbacks, native optimizer
outcomes before post-fit callbacks, and raw mode/gradient/Hessian geometry before
curvature diagnostics. Construction requires optimizer success, full-gradient
infinity norm at most the declared tolerance, positive curvature and a bounded
condition number. Projected boundary convergence is insufficient. Only
roundoff-scale Hessian asymmetry is averaged, with raw and used matrices saved;
there is no jitter, clipping or automatic retry. Failed attempts retain their
reason and available evidence. Unexpected faults propagate with the plan saved.

```shell
uv run --no-sync python examples/laplace_unit_integration.py new-laplace-control
```

This example uses the same sparse/dense target and independent marginal/quadrature
references. Starts at -2 and +2 are selected before evaluation. An additional
prespecified zero start is diagnostic: its dense-unit saddle is refused and kept
in the complete search history. It is never retrospectively selected or hidden.
A failed selected start yields failed integration attempts rather than an invented
proposal. Both one-local-plus-defensive and two-local-plus-defensive mixtures use
their actual normalized whole-mixture densities, at 256 and 4096 draws with twenty
independently addressed repetitions: 160 planned integrations. Nodes are saved
before target evaluation and diagnostics; raw weights and results remain retained.

Local construction does not demonstrate global mode discovery or tail coverage.
The finite synthetic bank compares local proposals against independent references;
it is not a general adequacy certificate. Native right-tail diagnostics remain
separate from the raw estimator. General support assurance, summed-likelihood/
curvature/refit stability, backend AD, automatic recovery and posterior calibration
require their own qualification. The active scope is
[integration issue #18](https://github.com/ACCIDDA/op_infer/issues/18).

## Supplied nodes and retained raw stages

`evaluate_importance_nodes` separates evaluation from sampling. It returns owned,
read-only nodes, target log values, each component's log density, the actual
whole-mixture log density, raw log weights and per-node outcomes, alongside
`UnitIntegrationResult`. A partial numerical refusal leaves unavailable stages
as `None` and labels the batch unresolved; it does not invent an individual
failure location. Planned, evaluated, invalid and unresolved counts remain
separate. Zero target values outside a bounded target retain their place in the
full denominator. An all-zero bank remains unreadable under the existing
contract.

The evaluator computes an equal-weight importance mean under the caller's
proposal/node construction. It is not arbitrary weighted quadrature. Declare
`iid`, `randomized_qmc`, `deterministic` or `dependent` explicitly; these labels
and replicate identities do not authenticate independence, normalization or
support. RQMC uncertainty belongs to independently randomized complete
scrambles, never the dependent nodes within one scramble. No uncertainty
interval or ESS adequacy threshold is inferred here.

Supply a fresh `directory` to retain the plan, integration-module hash and tool
versions, then nodes **before any callback**, target values, each returned
component density before the next callback, mixture density and raw weights.
Arrays retain nonfinite values in `.npy`; JSON contains finite values or null.
An existing directory is refused. Programming faults retain a `fault.json` and
propagate without a successful result record. Expected numerical refusals retain
a failed result and the available raw stages. Storage faults propagate. This is
single-writer process-failure retention, not a transactional database or a
power-loss durability guarantee. Without a directory the caller owns persistence.
Callback and target identities remain caller declarations. Masked arrays and
non-real or non-floating callback arrays are refused before conversion; malformed
callback values are retained as faults. Finite nodes must remain finite in float64.

### Exception migration

Only `NumericalIntegrationError` is converted into a numerical failed attempt.
This also applies to `integrate_unit_importance`, which retains its summary
return and iid sampling interface and delegates evaluation to the same core.
Callbacks that previously relied on broad `ValueError`, `TypeError`,
`ArithmeticError` or `RuntimeError` conversion must catch the specific expected
native solver refusal and raise `NumericalIntegrationError` explicitly. Do not
wrap all native exceptions: shape errors and programming faults must propagate.
The iid wrapper does not persist partial sampler state; use the supplied-node
interface with a retained node bank when raw evaluation artifacts are required.

Run `python examples/supplied_importance_nodes.py --directory /path/to/new-bank`
for a retained common-node bounded-target control. The nodes are deterministic
controls, so the example claims arithmetic equivalence and no Monte Carlo
uncertainty or applied-model qualification.

### Read the retained attempt

The [raw evaluation record](api.md#op_infer.integration.ImportanceEvaluation)
and [attempt summary](api.md#op_infer.integration.UnitIntegrationResult) document
all fields, including owned raw stages and unavailable estimates. For the first
attempt in the supplied-node example, selected fields of `result.json.summary`
are:

```json
{
  "status": "estimated",
  "draw_count": 4,
  "completed_draw_count": 4,
  "finite_weight_count": 2,
  "zero_weight_count": 2,
  "invalid_weight_count": 0,
  "ess": 2.0
}
```

All four nodes remain in the mean; two have exact zero target weight. The raw
ESS of two and the `estimated` status give no accuracy or mode-coverage verdict.
The existing example test reads this excerpt and checks it against the actual
saved attempt. The [paired assessment fields](api.md#op_infer.integration_study.PairedIntegrationAssessment)
likewise distinguish planned rows, side-specific successes, retained pairs,
unavailable intervals and complete versus observed cost.

## Frozen defensive mixtures

`mixtures.FrozenImportanceMixture` binds ordered native proposal callbacks, exact
weights, strictly positive component floors, coordinate/base-measure identity,
and normalized-law/support declarations. Construction records retain unsuccessful
local attempts and excluded candidates. Every active component needs one retained
construction record. Excluded candidates cannot remain active. The fingerprint
binds these declarations; it does not authenticate callbacks or freeze their
external mutable state. The caller retains responsibility for normalized laws,
support and unchanged callback behavior.

`fit_defensive_mixture` uses native SciPy SLSQP to minimize the weighted negative
log whole-mixture density on a **development** bank. The bank must come from the
initial frozen mixture and retain its original target, proposal, node digest,
sampling declaration and complete planned count. Raw importance weights are
normalized stably for this finite-bank cross-entropy objective. Valid zero-weight
rows remain in the bank with zero contribution. Invalid/all-zero banks and
underflow of positive normalized mass are unreadable; no rows are dropped.
This objective does not minimize the importance estimator's second moment or
establish coverage of unseen modes. The missing-mode control retains a successful
fit with high raw ESS and a wrong integral.

All retained components have declared positive floors, including a defensive
floor. The optimizer may change weights within those controls; the adapter never
clips, renormalizes or deletes a returned component to make a result acceptable.
An unsuccessful or invalid native output yields no replacement mixture and keeps
its native weights and diagnostics. A fresh directory retains initialization,
floors and optimizer controls before fitting, then raw bank arrays, normalized
fitting contributions and the native outcome. The binding and fitting receipt
retain the helper source hash and Python/package versions; the public example
also binds its own source and native Laplace helper. Without a directory, the required
`receipt_identity` declares the caller-owned persistence record. Unexpected
optimizer faults propagate with available artifacts retained.

The successful frozen mixture binds the development target, original mixture,
bank and fitting identities. Evaluation passes its components and weights to
`evaluate_importance_nodes` without refitting. Use a separately addressed,
independent evaluation design; distinct identity strings alone do not establish
statistical independence. Neither native local construction nor development-bank
fitting searches globally for modes. A full-space Gaussian remains full-space
when its mode search used finite bounds; outside-box target zeros stay in the
importance denominator.

Run `python examples/defensive_mixture.py --directory /path/to/new-control` for
native local Laplace construction, a retained Hessian refusal, development-only
weight fitting and an independent-bank boxed-mixture integral control. The exact
reference integral and all local/development/evaluation artifacts are retained.
This manufactured control does not qualify an applied biological target.

## Paired precision and cost

`integration_study.assess_integration_pair` compares complete evaluations using
native trade-study paired mean-difference intervals. Supply every planned
replicate on both sides, including failed, unreadable and not-run attempts.
Unsuccessful attempts have no usable value; their receipts and measured costs
remain in the report. The interval's actual finite-pair IDs and conditional
status are explicit. Side-specific spread uses each side's own successful IDs,
which can differ from the paired subset. No automatic precision verdict or ESS
threshold is supplied: `precision_requirement` retains the consumer's rule for
its registered reader.

Declare raw integral estimates, log estimates or reference errors as separate
observables. The mean of log estimates is not an unbiased estimate of the log
integral. Sample SD uses `ddof=1`; estimated MCSE assumes independent,
finite-variance complete evaluations and is conditional on successful attempts
and the fixed fitted proposal/development bank. It does not include variation
from proposal training. Fewer than two successful replicates leave spread/MCSE
unavailable. Zero empirical spread establishes no precision guarantee. Heavy-tail
coverage and applied-model adequacy need their own evidence.

Keep iid evaluations and independent randomized-QMC **whole scrambles** in
separate panels; never treat nodes within a scramble as independent replicates.
Deterministic comparisons have descriptive differences and no Monte Carlo
interval or MCSE. Each side must bind one frozen proposal/development identity.
Declare common physical nodes, shared base addresses with explicit transforms,
or independently addressed sides. Physical-node digests must match for completed
pairs; distinct replicate addresses are required within each side. These checks
do not authenticate statistical independence or the validity of the supplied
proposal/node construction. Common physical nodes naturally compare numerical
settings under the same sampling law; transformed proposal comparisons need
their actual sampling measures and transforms.

`CostLedger` records disjoint measured fitting, setup, compilation and evaluation
seconds. Include unsuccessful work. Charge one-time fitting/setup once per side;
charge repeated work in its actual trial. Declare shared-cost allocation
explicitly. Unknown phases remain `None`; the observed subtotal is separate from
a complete total, which is unavailable while any phase is unmeasured. Summed
task seconds are distinct from whole-study wall time and hardware utilization.
All raw ledgers and allocation declarations remain visible.

A fresh artifact directory retains the complete input plan and runtime/source
receipt before numerical summaries or native resampling. Nonrepresentable side
spread, paired differences or native endpoints become unavailable with reasons;
a failed paired subtraction does not silently delete that pair. Native interval
outputs are retained as arrays, including nonfinite values. Unexpected faults
propagate with available artifacts retained. Without a directory, the required
caller-owned receipt identity supplies the persistence boundary.

Run `python examples/integration_precision_cost.py --directory /path/to/new-study`
for separate iid and native scrambled-Sobol Gaussian controls, common nodes,
an intentional one-sided numerical refusal and measured task costs. No proposal
fitting or solver compilation occurs in this example, so those phases are
explicit zero work. Bank setup is shared equally per pair, and proposal setup
is allocated equally across the two sides and two panels. Timings include the
recorded evaluation/artifact boundary; they do not establish biological-model
throughput or total assessment/reporting cost.

For caller-declared multiple starts, see [bounded multistart construction](multistart-proposals.md), with retained duplicates, failed geometry and independent missed-mode controls.
