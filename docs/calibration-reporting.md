# Learning and directional calibration reports

Issue [#57](https://github.com/ACCIDDA/op_infer/issues/57) tracks these scoped
reporting additions. Existing contraction fields, BH-adjusted rank tests and
saved gate decisions retain their meanings. These summaries do not certify a
posterior or automatically change a study decision.

## Variance reduction

`op_infer.reporting.variance_reduction(draws, prior_sd)` reports
`1 - sample_variance(draws) / prior_sd**2`, with `ddof=1`. Negative values mean
variance increased. The existing `posterior_contraction` instead reports the
posterior SD divided by the prior SD. Label the statistic explicitly.

For a bank, average the per-replicate variance reductions. Transforming an
average SD ratio produces a different statistic: SD ratios 0.5 and 1.5 give mean
variance reduction -0.25, whereas squaring their mean would give zero. No existing
aggregate artifact field has been redefined.

## Type S and Type M

Declare the selection rule before generating a fixed bank. Supply one
`DirectionalRecord` for every planned independent replicate, including failed
fits. `directional_summary` reports the wrong-sign proportion among successful,
selected, nonzero-truth trials (Type S), and their mean absolute estimate divided
by absolute truth (Type M). These definitions follow
[Gelman and Carlin (2014)](https://doi.org/10.1177/1745691614551642).

Type M is an exaggeration factor. Its reported Monte Carlo standard error uses
the independent selected replicates; it is not a binomial interval. Wilson
intervals are supplied by the optional `study` dependency for the selection and
wrong-sign proportions. They are marginal intervals, without adjustment across
multiple estimands or analyses. No selected trials yields undefined Type S/M,
not a zero error rate. Null truths have separate selection counts: dividing by
zero truth is undefined. Failed attempts remain counted, with bounds on the
planned-bank selection fraction; the conditional summaries do not bound the
unobserved Type S/M outcomes of failures. Preserve the original decisions and
failure records alongside this summary.

## Simultaneous ECDF differences

`simultaneous_ecdf_band(values, key=..., support_size=...)` produces an envelope
for an empirical CDF minus its declared null CDF over a fixed grid. Omit
`support_size` for continuous uniform PITs. For equally likely SBC ranks from
zero through M, supply normalized ranks `rank / M` and `support_size=M+1`.
All ranks must share that support. Posterior ties require an appropriate
randomized-rank construction upstream; dependent replicates or unequal rank
support do not satisfy this null.

The discrete null is a step function, including its atom at zero. Subtracting
`x` from an ECDF of finite ranks would show an artificial discrepancy. Endpoint
atoms remain visible. The simultaneous probability is simulated from independent
uniform replicates using the binomial-envelope construction in
[Säilynoja, Bürkner and Vehtari's reference implementation](https://github.com/TeemuSailynoja/simultaneous-confidence-bands).
The implementation is checked against the public ArviZ implementation and exact
finite binary-rank enumeration. Inclusive upper boundaries use the outward
adjacent floating-point probability when inverting a binomial CDF.

Supply an explicit `RandomKey`; the result retains its address, simulation count,
null support, grid and adjusted pointwise probability. The requested confidence
is approximate because it is estimated by simulation. The envelope applies only
to that grid and one estimand, under independent replicates; it gives no joint
coverage across estimands. Fix the grid before inspecting values. Work bounds
refuse large allocations, and large banks require an explicit smaller grid.
Existing BH-adjusted rank tests remain separate decisions.

## Checks

`just qualify-reporting` requires actual study and ArviZ reference packages.
Tests compare Type S/M to independent Gaussian tail integrals, retain failed and
null cases, enumerate all binary-rank outcomes (including point masses), and
compare continuous envelopes to ArviZ. These are synthetic controls, not evidence
of calibration for an applied model.
