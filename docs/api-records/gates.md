# Gates record fields

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## Gate

`op_infer.gates.Gate`

| Field | Contract |
| --- | --- |
| `lower` | Optional inclusive finite lower bound; at least one bound is required. |
| `metric` | Separately named scalar input metric read by this criterion. |
| `name` | Unique criterion name within the specification. |
| `role` | adequacy controls readability; decision controls the substantive pass after adequacy. |
| `upper` | Optional inclusive finite upper bound, no smaller than lower. Missing/nonfinite metrics cannot pass. |

## GateAmendment

`op_infer.gates.GateAmendment`

| Field | Contract |
| --- | --- |
| `reason` | Nonempty explanation for the prospective change. |
| `recorded_at` | Caller-supplied timezone-aware amendment timestamp; the library does not authenticate chronology. |
| `seen_before_amendment` | Tuple of result-artifact references already seen; empty explicitly declares none were seen. |
| `supersedes` | Artifact reference identifying the previous saved decision contract. |

## GateSet

`op_infer.gates.GateSet`

| Field | Contract |
| --- | --- |
| `amendment` | Optional prospective revision disclosure retaining the superseded contract and already-seen evidence. |
| `context` | Reference identifying estimator/design/prior or other decision context. |
| `gates` | Ordered nonempty criteria; saved before evaluation and checked again on load. |
| `key` | Immutable addressed key passed to the seeded evaluator; the callback owns actual native RNG use. |
| `name` | Nonempty specification identifier. |
| `preconditions` | Ordered upstream criteria that must be discharged before evaluation; empty preserves legacy serialization. |
| `schema_version` | Integer gate specification serialization version, currently 1. |
| `stage` | Declared workflow stage for these criteria. |

## GateOutcome

`op_infer.gates.GateOutcome`

| Field | Contract |
| --- | --- |
| `name` | Criterion name matching its position in the specification. |
| `value` | Finite scalar metric read for this criterion, or absent when unavailable. |

## GateRecord

`op_infer.gates.GateRecord`

| Field | Contract |
| --- | --- |
| `evidence` | Reference identifying the exact diagnostic inputs. |
| `outcomes` | One retained scalar outcome per criterion in specification order, including unavailable and failed values. |
| `remedies` | One optional remedy artifact reference per precondition, retained in declaration order. |
| `upstream` | Complete upstream records in precondition order; their specification and criterion statuses are checked. |
| `specification` | Saved immutable GateSet used for evaluation. |