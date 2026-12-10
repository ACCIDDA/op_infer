# Construct, freeze and evaluate an importance proposal

Importance integration estimates a declared target integral. Proposal fitting,
numerical solver settings and Monte Carlo uncertainty are separate parts of that
calculation. Keep each part visible before comparing total precision and cost.

Use development source containing the supplied-node, defensive-mixture and
precision–cost interfaces. Install the study extra with `uv sync --dev --extra
study`; record the exact public commit and dependency freeze. The examples below
use NumPy/SciPy CPU arrays and independently known manufactured answers. They do
not execute an application solver or establish application adequacy.

## Start with an explicit target and measure

The defensive-mixture example uses a two-mode Normal mixture restricted to a
box. Its integral is independently available from Normal CDF differences.
The local Gaussian proposal fitted inside that box remains a normalized
full-space Gaussian. A constraint on the optimizer does not truncate or
renormalize the resulting distribution.

Evaluate the full mixture density at every supplied node:

\[
\log q(x)=\operatorname{logsumexp}_j(\log\alpha_j+\log q_j(x)),
\qquad \log w(x)=\log f(x)-\log q(x).
\]

The ordinary raw estimate averages all planned weights. Draws outside the target
box can have zero weight and still belong in that denominator. Clipping them or
silently drawing replacements changes the proposal law. A numerical solve failure
is instead unresolved; it is not a biological zero or permission to discard a
row. The target's coordinates, Jacobians, base measure and normalization remain
caller declarations.

## Build on development data, then freeze

```sh
uv run --no-sync python examples/defensive_mixture.py --directory NEW-mixture
```

This example retains native local construction attempts, fits mixture weights on
development nodes, adds a declared defensive component and freezes the resulting
mixture before evaluation on a separate bank. Failed local constructions remain
in history. Retaining several local modes does not prove that all important mass
was discovered; a defensive component must have the declared normalized density
and intended support.

Inspect the saved source/dependency, construction, development and frozen-mixture
artifacts before the evaluation summary. Proposal-training cost is part of the
comparison even if the final integrator only sees a frozen proposal.

For a worked comparison of weight-only and geometry fitting, including known
missed-mode and heavy-tail failures, see [development-only geometry fitting](development-geometry.md).

## Separate node generation from evaluation

```sh
uv run --no-sync python examples/supplied_importance_nodes.py --directory NEW-nodes
```

This smaller boxed-Normal control compares two numerical targets at exactly the
same four physical nodes. It checks the whole-mixture raw-weight formula and
preserves two legitimate zero weights. It is a deterministic common-node control,
not a four-draw Monte Carlo uncertainty estimate. The integrator persists nodes
before expensive callbacks and then records proposal densities, target values,
raw weights and outcomes. Declared `NumericalIntegrationError` refusals retain
failed attempts; programming faults propagate with their artifacts.

Common nodes isolate a numerical-setting difference from differences in sampling.
They do not make a biased numerical target accurate or create independent
replicates from dependent points.

## Compare precision and the whole cost

```sh
uv run --no-sync python examples/integration_precision_cost.py --directory NEW-cost
```

This complementary known-answer control retains paired settings, independent iid
banks and independent randomized-QMC scrambles, including a declared failure.
Read their uncertainty panels separately: iid draw-level reasoning does not apply
to dependent points within a scramble. Repeated independently randomized scrambles
supply the RQMC replication units.

The ledger includes preparation and all planned attempts, including unsuccessful
work. Paired differences describe the actual common successful subset and retain
side-specific success counts. An apparently precise finite subset does not repair
an unresolved planned evaluation. Compare setup, proposal fitting, compilation,
execution and failures under a declared reuse scope; do not pay a shared setup
cost repeatedly or omit it entirely. These three examples are complementary
controls with different manufactured targets, not one pooled scientific result.

There is no universal ESS acceptance threshold. Raw ESS and tail diagnostics are
descriptive, and application-linked precision requirements belong to the caller.
Predictive PSIS is a different operation; smoothing inner importance weights does
not create a valid evidence estimate.

Continue to [the integration reference](unit-integration.md),
[predictive recovery](predictive-recovery-workflow.md) and
[the stack workflow](op-stack-workflow.md). Each command requires a new output
path. These small analytic CPU examples belong to quick software qualification;
large proposal searches or application solver banks need their own fixed plan
and resource budget.
