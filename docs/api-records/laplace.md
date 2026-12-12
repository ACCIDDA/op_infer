# Laplace record fields

These tables supplement the generated signatures. Records retain unsuccessful work; numerical adequacy and support remain separately qualified. See the [unit integration guide](../unit-integration.md), [multistart guide](../multistart-proposals.md) and [geometry guide](../development-geometry.md).

## LaplaceModeRecord

`op_infer.laplace.LaplaceModeRecord`

| Field | Contract |
| --- | --- |
| `attempt_id` | Caller-assigned identity of this search attempt. |
| `evaluations` | Native optimizer function-evaluation count when available. |
| `gradient_norm` | Infinity norm of the full gradient of negative log target at the candidate, in declared coordinates, when available. |
| `iterations` | Native optimizer iteration count when available. |
| `optimizer_success` | Native optimizer success flag when reached; otherwise absent. |
| `plan_identity` | Digest identity of the immutable search plan written before callbacks. |
| `precision_condition` | Condition number of the checked precision matrix when available; construction requires the planned bound. |
| `precision_min_eigenvalue` | Smallest eigenvalue of the checked negative-log-target Hessian when available; construction requires positive definiteness. |
| `proposal_identity` | Identity of the constructed normalized full-space Gaussian; absent after refusal. |
| `reason` | Retained construction or refusal explanation. |
| `status` | constructed or failed; successful optimization alone is insufficient for construction. |

## LaplaceProposal

`op_infer.laplace.LaplaceProposal`

| Field | Contract |
| --- | --- |
| `proposal` | Normalized ImportanceProposal on all real integration coordinates when constructed; absent on failure. Finite search bounds do not truncate its support. |
| `record` | Retained search outcome, including refusal history. |

## MultistartLaplace

`op_infer.laplace.MultistartLaplace`

| Field | Contract |
| --- | --- |
| `attempts` | All completed LaplaceProposal attempts in start order, including constructed candidates later excluded as duplicates. |
| `components` | Retained normalized proposal components after the declared distance-based exclusion rule. |
| `constructions` | Complete construction history with retained, failed and excluded statuses for mixture assembly. |
| `elapsed_seconds` | Per-attempt elapsed wall times in seconds, in attempt order, including failed and excluded attempts. |
| `plan_identity` | Identity of the immutable ordered multistart plan. |
| `total_elapsed_seconds` | Total multistart construction wall time in seconds, including orchestration; not merely successful-component time. |