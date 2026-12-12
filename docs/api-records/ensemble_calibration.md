# Ensemble calibration record fields

Here R counts successful finite replicate summaries and M counts members. Report failed replicates separately through n_failed. Means and SDs use estimand units; SD is posterior spread, not Monte Carlo SE (from_draws uses ddof=0). Frozen records do not freeze buffers; truth may alias the caller array.

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## MemberRecords

`op_infer.ensemble_calibration.MemberRecords`

| Field | Contract |
| --- | --- |
| `atoms` | Whether the estimand has atoms; standardized-error quantities are undefined for that case. |
| `member_mean` | Per-member posterior means of shape (M,R). |
| `member_pit` | Per-member PITs in [0,1], shape (M,R), randomized when atoms is true. |
| `member_sd` | Per-member posterior SDs of shape (M,R); may be zero for atomic estimands. |
| `mixture_mean` | Equal-weight mixture means of shape (R,). |
| `mixture_pit` | Mixture PITs in [0,1], shape (R,), distinct from a pooled member pass verdict. |
| `mixture_sd` | Mixture posterior SDs of shape (R,), including between-member variation. |
| `truth` | Truth vector of shape (R,) over independent replicates. |