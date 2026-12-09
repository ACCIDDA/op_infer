# Unit-wise PSIS and independent refit recovery

`op_infer.adapters.psis.psis_unit` evaluates one complete held-out unit from an
already assessed full-data posterior. Supply aligned chain-by-draw host NumPy
log likelihoods for that unit, a prespecified tail threshold and relative
efficiency, and `PSISContext`. The context binds the model, complete dataset,
held-out unit and complement, predictive target, execution and full-fit artifact.
Its qualification must be bound to that full fit. These references are explicit
caller claims; the helper does not authenticate external artifacts.

Declare independent units or complete clusters, the likelihood factorization and
predictive scoring measure. Preprocessing or unit-specific latent effects can
change the conditioning/marginalization target; a finite per-observation density
does not establish the required complete-unit factor. Choose controls before
examining tail diagnostics. Full-posterior adequacy and the PSIS tail assessment
are distinct requirements.

The diagnostics extra supplies native
[ArviZ Stats `array_stats.psislw`](https://python.arviz.org/projects/stats/en/stable/api/generated/arviz_stats.base.array_stats.psislw.html).
The supported ArviZ Stats 1.x kernel negates its input, so this adapter passes
unit log likelihoods to smooth inverse-likelihood weights. SciPy owns
normalization and log-sum-exp mixture evaluation. Independent Gaussian
complement references qualify the sign and predictive-density calculation on
current and minimum dependencies. This interface does not reimplement smoothing,
a sampler or comparison statistics.

Save inputs and the plan before calling. The result retains content references,
implementation sources, versions, controls, complete draw shape, nonfinite count,
raw and smoothed diagnostic values and the outcome. Nonfinite/nonrepresentable
float64 inputs are not filtered. Expected native refusals become failed records;
unexpected programming faults propagate. Native weights, when returned, are
owned read-only arrays, and remain diagnostic only after an unsuccessful attempt.
The caller retains the arrays with the record.

`usable_log_predictive` is absent after a failed, undefined or nonfinite outcome.
A finite plain-importance diagnostic cannot repair it. No threshold is chosen
automatically, and passing the declared tail rule is not an inference adequacy
certificate, MCSE bound or universal sample-size guarantee. Constant likelihoods
with undefined native tails remain unsuccessful under this PSIS contract.

## Recovery preserves the original failure

`PSISRefitRecovery` stores the entire unsuccessful importance attempt beside a
separate `LOORecord`. The refit must have an adequate finite score, the same
unit/complement, model, complete dataset and predictive target. Its qualification
must be explicitly qualified with evidence and scoped to its actual fit artifact.
A changed target, different dataset, unqualified refit or unrelated qualification
cannot become a recovery. The original record, raw diagnostics, status and content
reference remain present in the serialized recovery.

Use `run_unit_refits` for caller-owned complement conditioning. Keep full failure
history, including independently attempted recoveries. Do not convert a failed
plain-importance number into a scored refit record. The existing
`paired_refit_summary` delegates comparison/resampling to trade-study and reports
side-specific exclusions, actual paired finite denominators and a fixed reading
rule. Its summary remains conditional on that subset; a recovery wrapper does
not claim recovery of an entire scientific population.

## Reproduce the bounded control

```sh
just qualify-psis
uv run --no-sync python examples/psis_recovery.py NEW_DIRECTORY
```

The example saves exact Gaussian complement fits and a fixed 100000-quantile
full-posterior integration bank. Four native PSIS predictive densities are
compared with independently conditioned predictive Normal densities. The fixed
maximum absolute log-density error is 0.005. A separately registered stringent
tail rule deliberately fails for the last unit; an evidence-bound exact refit is
then recorded as recovery, preserving that failure and its diagnostic-only plain
estimate. This is a deterministic synthetic integration control, not SBC, MCMC
adequacy evidence or a recommendation to tighten/relax thresholds after seeing
results. The output directory is new and refuses reuse; executor attempts retain
their own immutable manifests and addressed random keys.
