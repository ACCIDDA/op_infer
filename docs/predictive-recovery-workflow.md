# Keep the failed predictive attempt when a refit recovers a unit

Define the held-out unit and conditioning data before selecting a predictive
method. A complete subject, household or time series is not interchangeable with
one scalar observation. The likelihood factor, preprocessing, individual effects
and training complement must agree across the full fit, approximate predictive
calculation and independent refit.

The [native Gaussian example](psis-recovery.md) uses four scalar units. It retains
an intentionally failed PSIS attempt and then performs an exact conjugate refit
on the explicit complement. This small example qualifies the record contract;
it does not establish a complete-subject likelihood for a hierarchical application.

```sh
uv sync --dev --extra study --extra diagnostics
uv run --no-sync python examples/psis_recovery.py NEW-psis
```

Use the extras and exact command in the [PSIS guide](psis-recovery.md) if your
checkout differs. Record the public commit, dependencies and source receipts;
these interfaces may be ahead of the latest published package.

## Read the attempt chain

1. Inspect the original fit identity, declared held-out unit, complete planned
   draw count and native diagnostic outcome.
2. If the approximation fails, keep its raw diagnostics and failure status.
   A finite plain-importance diagnostic is not automatically a usable score.
3. Bind a new fit to the explicit complementary training IDs and the intended
   target. A refit on an unspecified subset is not interchangeable.
4. Record fit adequacy and score qualification separately. Retain both the
   failed original attempt and the qualified recovery.
5. Summarize every planned unit. A paired comparison on the common finite subset
   must state that conditional denominator and each side's failures.

[Unit-refit records](unit-refits.md) provide the orchestration boundary;
[PSIS recovery](psis-recovery.md) supplies the native diagnostic/recovery contract.
Unexpected software faults propagate. A later successful refit does not erase the
cost or diagnostic history of the failed path.

This is held-out predictive comparison. Inner integration error in a unit's
likelihood remains distinct from the outer PSIS tail diagnostic. Neither that
outer diagnostic nor a qualified refit certifies marginal evidence, and neither
recovers a whole-population comparison from a selected finite subset.

The example refuses an existing output directory and saves source-bound fits,
data, diagnostic arrays and recovery records. Its analytic reference permits
small CPU checks. Applied fits, Monte Carlo precision and full-fit adequacy need
their own qualification and resource budget.
