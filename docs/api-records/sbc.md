# Sbc record fields

Frozen records retain caller-owned callback, diagnostic and array objects. Data quantities return a scalar at truth or shape (S,) for posterior draws on the same data. Execution failed counts include resumed failures; written plus resumed equals requested.

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## SBCEstimand

`op_infer.sbc.SBCEstimand`

| Field | Contract |
| --- | --- |
| `atoms` | Whether randomized tie/atom handling is required for ranks. |
| `prior_sd` | Finite positive caller-supplied prior SD in the same estimand units for contraction reporting. |
| `value` | Callback mapping parameter truth or posterior arrays to one scalar estimand or one value per draw. |

## SBCDataQuantity

`op_infer.sbc.SBCDataQuantity`

| Field | Contract |
| --- | --- |
| `atoms` | Whether data-dependent quantity ranks require randomized atom handling. No fixed prior-SD contraction is manufactured. |
| `value` | Callback evaluated at truth and posterior parameters on the exact same simulated dataset; caller owns masks and likelihood factorization. |

## SBCFit

`op_infer.sbc.SBCFit`

| Field | Contract |
| --- | --- |
| `adequate` | Explicit adequacy verdict required for MCMC fits; the runner does not qualify the diagnostic itself. |
| `diagnostics` | Retained per-fit diagnostic mapping. |
| `draws` | Caller-owned mapping of scalar parameter-variable arrays of shape (S,), sharing one posterior draw dimension; the record does not freeze array buffers. |
| `effective_sample_size` | Finite supplied ESS required for MCMC bookkeeping, otherwise optional. Evenly spaced selection up to floor(ESS) does not prove independence. |
| `kind` | independent or mcmc; seed members are not implicitly independent MCMC draws. |

## SBCExecution

`op_infer.sbc.SBCExecution`

| Field | Contract |
| --- | --- |
| `failed` | Number of unsuccessful requested replicate outcomes, retained in planned denominators rather than dropped. |
| `requested` | Number of replicate IDs requested in this invocation, including unsuccessful attempts. |
| `resumed` | Number of matching existing replicate records reused without recomputation. |
| `written` | Number of new replicate records written by this invocation. |