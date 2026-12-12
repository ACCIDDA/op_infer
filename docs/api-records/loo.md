# loo record fields

These contracts supplement generated signatures. This module provides core orchestration; native fit/scoring callback dependencies remain caller-owned. Retain failed attempts and original inputs. See the [capabilities and execution map](../capabilities.md) and [API workflow inventory](../api-coverage.md).

## LOOUnit

`op_infer.loo.LOOUnit`

| Field | Contract |
| --- | --- |
| `data` | Caller-owned unit data passed to fit and scoring callbacks. |
| `identity` | ArtifactReference binding the unit data declaration. |
| `unit_id` | Unique complete independent unit or cluster identity. |

## LOOFit

`op_infer.loo.LOOFit`

| Field | Contract |
| --- | --- |
| `adequate` | Explicit caller assessment controlling whether scoring may proceed; no automatic sampler certification. |
| `artifact` | Reference to the retained fit artifact. |
| `posterior` | Caller-owned native fit consumed by the scoring callback. |

## LOORecord

`op_infer.loo.LOORecord`

| Field | Contract |
| --- | --- |
| `data_identity` | Complete dataset identity used to bind cached and paired attempts. |
| `execution` | Fit and scoring execution contract reference. |
| `fit_artifact` | Retained fit reference when available; required for scored outcomes. |
| `key` | Addressed fit random key. |
| `model` | Model artifact identity. |
| `reason` | Optional explanation retaining inadequate, numerical or expected-failure history. |
| `score` | Finite held-out log predictive score only for scored status; otherwise absent. |
| `score_key` | Separately addressed scoring random key. |
| `status` | scored, inadequate, nonfinite or failed. Unsuccessful attempts have no usable score. |
| `target` | Predictive observable/window and scoring-definition identity. |
| `training_ids` | Complete complementary training IDs in declared order, excluding the held-out unit. |
| `unit_id` | Identity of this planned held-out unit. |