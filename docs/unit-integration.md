# Raw per-unit importance integration

`integration.integrate_unit_importance` evaluates one caller-defined integral
using a normalized proposal mixture. Every point is weighted by the density of
the whole mixture, including its component probabilities. `ImportanceProposal`
binds a sampler and log density to an explicit identity. The immutable result
retains unit, parameter, attempt, target, proposal and draw identities, a node
digest, planned/completed counts, raw Kish ESS and zero/invalid weight counts.

The caller owns the integration measure, latent prior, coordinate Jacobian,
bounds, normalized proposals and support qualification. Include each prior and
Jacobian exactly once. There is no automatic mode search, Laplace proposal,
adequacy gate or exact pseudo-marginal inference claim. Expected numerical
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
to report Pareto k. Smoothed weights are **not** used to replace the raw integral.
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

This bounded NumPy CPU implementation does not supply general Laplace mode
search, automatic support assurance, summed-likelihood/curvature/refit stability,
unit predictive scoring, backend AD or posterior calibration. The broader
[integration issue](https://github.com/ACCIDDA/op_infer/issues/18) remains open for
those qualification and interface extensions.
