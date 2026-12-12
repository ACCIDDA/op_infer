# adapters.psis record fields

These contracts supplement generated signatures. Native operations require the declared optional extra; a skipped core test is not native qualification. Retain failed attempts and original inputs. See the [capabilities and execution map](../capabilities.md) and [API workflow inventory](../api-coverage.md).

## PSISContext

`op_infer.adapters.psis.PSISContext`

| Field | Contract |
| --- | --- |
| `data_identity` | Identity of the complete dataset and its preprocessing. |
| `execution` | Execution contract reference for this PSIS attempt. |
| `model` | ArtifactReference of the fitted model. |
| `posterior` | Identity of the assessed full-data posterior fit. |
| `posterior_qualification` | Qualified evidence scoped to that exact full-data posterior; references do not authenticate external artifacts. |
| `target` | Reference defining predictive observable, window and complete-unit likelihood factorization. |
| `training_ids` | Distinct nonempty complementary training-unit identities, excluding unit_id; completeness remains a caller declaration. |
| `unit_id` | Identity of the complete held-out independent unit or cluster. |

## PSISAttempt

`op_infer.adapters.psis.PSISAttempt`

| Field | Contract |
| --- | --- |
| `backend_versions` | Exact installed native backend versions. |
| `context` | Complete unit, target, data and qualified full-posterior context. |
| `controls` | Reference identifying prespecified PSIS controls. |
| `implementation` | Content reference identifying the native PSIS wrapper implementation. |
| `log_likelihood` | Content reference for original complete-unit log likelihood inputs. |
| `max_pareto_k` | Prespecified finite positive acceptance threshold strictly below one. |
| `n_nonfinite` | Count of nonfinite or nonrepresentable float64 likelihoods over all planned samples. |
| `pareto_k` | Native tail diagnostic outcome; availability alone does not imply acceptance. |
| `raw_log_predictive` | Plain-importance predictive diagnostic outcome; never a fallback usable score after failure. |
| `reason` | Nonempty failure explanation, absent for usable outcomes. |
| `relative_efficiency` | Positive relative-efficiency control passed to the native kernel. |
| `sample_shape` | Original (chain, draw) input shape: at least one chain, four draws per chain and 25 total draws; no samples are discarded. |
| `smoothed_log_predictive` | Native smoothed predictive diagnostic outcome, retained independently of acceptance. |
| `status` | usable, failed, nonfinite or undefined. Only usable supplies an accepted predictive score. |
| `usable_log_predictive` | Finite smoothed log predictive score only after successful native checks; absent for every unsuccessful attempt. |
| `weights` | Content reference of normalized native weights when available, even if diagnostic only. |

## PSISResult

`op_infer.adapters.psis.PSISResult`

| Field | Contract |
| --- | --- |
| `record` | Complete immutable successful or unsuccessful attempt record; caller retains original inputs and returned arrays. |
| `weights` | Owned read-only normalized float64 weights when computed; absent when unavailable and diagnostic only if record is unsuccessful. |

## PSISRefitRecovery

`op_infer.adapters.psis.PSISRefitRecovery`

| Field | Contract |
| --- | --- |
| `original` | Original unsuccessful PSIS attempt retained without replacing its failure history. |
| `qualification` | Qualified evidence scoped to the actual refit artifact, distinct from the original full-data-fit qualification. |
| `refit` | Scored independent complementary-unit refit matching unit, training identities, model, target and dataset. |