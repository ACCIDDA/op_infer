# Calibration reading record fields

The reader checks complete identities, method references and denominators; producers own numerical correctness, independence and statistical qualification. Interval compatibility does not establish equivalence or calibration. See [calibration reading policies](../calibration-readings.md) and the actual `examples/calibration_readings.py` workflow.

Metric values, endpoints and acceptable bounds use caller-declared metric units; no automatic unit conversion occurs. Full planned-bank equality is enforced by CalibrationRecord/evaluate rather than CalibrationEvidence alone.

## MetricEstimate

`op_infer.readings.MetricEstimate`

| Field | Contract |
| --- | --- |
| `lower` | Optional finite lower interval endpoint; both endpoints must be present together. |
| `method` | Reference identifying formula, assumptions, interval family/level and clipping/options. |
| `metric` | Named scalar metric for that quantity. |
| `n_usable` | Complete usable cohort size; zero forbids any point or interval value. |
| `point` | Finite metric estimate or absent when unavailable. |
| `quantity` | Consumer-defined estimand/quantity name. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |
| `upper` | Optional finite upper endpoint no smaller than lower. |

## CalibrationRule

`op_infer.readings.CalibrationRule`

| Field | Contract |
| --- | --- |
| `applies_to` | Nonempty unique tuple of point and/or interval reading names; both panels must cover the same quantity set. |
| `lower` | Optional inclusive finite acceptable lower bound; at least one bound is required. |
| `method` | Expected metric-method reference; must match evidence. |
| `metric` | Named metric selected from evidence. |
| `name` | Unique criterion identifier within the policy. |
| `quantity` | Quantity to which this criterion applies. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |
| `upper` | Optional inclusive finite acceptable upper bound, no smaller than lower. |
| `view` | band uses point in the point panel and interval overlap in the interval panel; point/lower/upper always select that fixed metric value. |

## ReplicateFailure

`op_infer.readings.ReplicateFailure`

| Field | Contract |
| --- | --- |
| `evidence` | Diagnostic artifact reference for the unsuccessful attempt. |
| `reason` | Nonempty failure explanation. |
| `replicate` | Planned replicate identity retained as unsuccessful. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |

## CalibrationEvidence

`op_infer.readings.CalibrationEvidence`

| Field | Contract |
| --- | --- |
| `context` | Scientific and estimator/design context reference, matching policy. |
| `failures` | Distinct failed replicate records, disjoint from usable identities. |
| `metrics` | Unique quantity/metric estimates all calculated on the same complete usable cohort; producer owns correctness and independence. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |
| `source` | Reference to the exact retained source bank. |
| `usable` | Unique usable replicate identities; combined with failures must cover the complete planned bank. |

## CalibrationPolicy

`op_infer.readings.CalibrationPolicy`

| Field | Contract |
| --- | --- |
| `amendment` | Optional prospective amendment disclosure; local registration alone cannot authenticate chronology. |
| `context` | Expected scientific and estimator/design context reference. |
| `governing` | Prespecified point or interval panel controlling the reported conclusion. |
| `max_failed_quantities` | Allowed count of distinct failed quantities, not individual failed criteria. |
| `max_failure_fraction` | Allowed failed-replicate fraction in [0,1] over the complete planned bank. |
| `minimum_usable` | Positive usable-replicate floor, at most planned bank size; falling below it prevents a pass. |
| `must_pass` | Distinct declared quantities that must pass regardless of failure allowance. |
| `name` | Nonempty registered policy identifier. |
| `rationale` | Nonempty explanation for the governing choice. |
| `replicate_ids` | Complete fixed nonempty bank of unique planned replicate identities. |
| `rules` | Nonempty unique named rules covering the same quantities in both panels and one method per named metric. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |

## RuleOutcome

`op_infer.readings.RuleOutcome`

| Field | Contract |
| --- | --- |
| `lower` | Actual finite lower input read by the rule, or absent if unavailable; equals upper for every fixed scalar view (point, lower or upper). |
| `rule` | Criterion identifier. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |
| `status` | pass, fail or unavailable; interval-band pass means overlap with acceptable bounds, not equivalence. |
| `upper` | Actual finite upper input read by the rule, or absent if unavailable. |

## Reading

`op_infer.readings.Reading`

| Field | Contract |
| --- | --- |
| `failed_quantities` | Distinct quantities with failed criteria, used for the quantity-level failure budget. |
| `name` | point or interval alternative panel. |
| `outcomes` | All applicable criterion inputs and verdicts, including unavailable evidence. |
| `reasons` | Retained adequacy or reading explanations. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |
| `state` | pass, fail or insufficient_evidence after replicate/failure floors and rule accounting. |

## CalibrationRecord

`op_infer.readings.CalibrationRecord`

| Field | Contract |
| --- | --- |
| `evidence` | Complete matching bank identities, failures and metric estimates; panels are derived on load, not mutable stored verdicts. |
| `policy` | Complete saved criteria and governing-panel choice. |
| `schema_version` | Integer inherited typed serialization schema version, currently 1. |