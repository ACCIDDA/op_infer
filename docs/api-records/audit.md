# Audit record fields

Any failed audited unit makes stability_label not assessable; an extrapolated estimate does not erase that failure. The stated noise interpretation requires independent original/audit errors and keys and independent per-unit errors; extrapolation after failures assumes missing-at-random within strata.

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## AuditSample

`op_infer.audit.AuditSample`

| Field | Contract |
| --- | --- |
| `edges` | Ordered diagnostic thresholds defining strata. |
| `seed` | Random seed used for the stratified selection. |
| `sizes` | Full population sizes in stratum order. |
| `strata` | Stratum index for each selected unit, aligned with units. |
| `taken` | Actual sample counts in each stratum, capped by its population size. |
| `units` | Selected zero-based unit indices, sampled without replacement within each diagnostic stratum. |

## StabilityEstimate

`op_infer.audit.StabilityEstimate`

| Field | Contract |
| --- | --- |
| `insufficient` | True if a nonempty stratum lacks two usable audited units; the missing variance estimate cannot establish stability. |
| `mc_sd` | Conservative SD estimate for full-total Monte Carlo noise under independent audit/original errors and keys and independent per-unit errors; NaN when insufficient. Failure extrapolation assumes missing-at-random within each stratum. |
| `n_failed` | Number of sampled units with nonfinite audit-minus-original differences, including subtraction overflow from individually finite scores. |
| `n_sampled` | Total audited sample size before excluding unusable values from variance estimation. |
| `shift` | Estimated audit-minus-original difference of full totals, expanded over strata; NaN when insufficient. |
| `shift_se` | Sampling SE of the expanded shift, including finite-population correction; NaN when insufficient. |