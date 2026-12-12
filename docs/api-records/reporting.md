# Reporting record fields

ECDF outputs are detached immutable one-dimensional tuples of equal length. Grid/CDF values and differences are dimensionless. Requested confidence relies on the declared null and independence assumptions and retains finite-simulation uncertainty.

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## DirectionalRecord

`op_infer.reporting.DirectionalRecord`

| Field | Contract |
| --- | --- |
| `estimate` | Finite successful estimate, or absent after failure. Selected estimates must assert a nonzero direction. |
| `selected` | Prespecified successful selection decision, or absent after failure; failed selection remains unknown in denominators. |
| `status` | succeeded or failed; failed attempts retain truth but cannot supply an estimate or selection decision. |
| `trial_id` | Unique planned independent replicate identity. |
| `truth` | Finite known truth, including zero-valued null cases. |

## ECDFBand

`op_infer.reporting.ECDFBand`

| Field | Contract |
| --- | --- |
| `confidence` | Requested simultaneous envelope confidence for one estimand on the declared grid. |
| `difference` | Observed ECDF minus null CDF at each grid position. |
| `grid` | Fixed evaluation grid selected before inspecting values. |
| `key_json` | Serialized addressed random key for envelope calibration. |
| `lower` | Simulated simultaneous lower difference envelope on the same grid. |
| `method` | Versioned simulated-binomial-envelope method identifier; not a replacement for adjusted testing across estimands. |
| `n` | Number of independent input ranks/PIT values. |
| `null_cdf` | Declared null CDF evaluated at grid positions. |
| `pointwise_probability` | Simulated calibrated pointwise interval probability underlying the simultaneous envelope. |
| `simulations` | Number of native calibration simulations; simulation uncertainty remains. |
| `support_size` | Number of equally likely discrete ranks when declared; absent uses a continuous Uniform(0,1) null. |
| `upper` | Simulated simultaneous upper difference envelope on the same grid. |