# Design record fields

Frozen fields do not deep-freeze caller mappings, callbacks or posterior buffers. Finite nonnegative design burden is validated by DesignStudy preflight, not by DesignDefinition alone. Construction, fit and scoring costs require separate accounting.

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## DesignObservation

`op_infer.design.DesignObservation`

| Field | Contract |
| --- | --- |
| `held_out` | Separate caller-owned scoring data for the same declared predictive target. |
| `target` | Reference identifying the held-out observable/window and scoring definition. |
| `training` | Caller-owned fitting data projected from the generated cohort. |

## DesignDefinition

`op_infer.design.DesignDefinition`

| Field | Contract |
| --- | --- |
| `cost` | Declared finite nonnegative design burden/cost in caller-chosen units; fitting/compilation cost needs separate accounting. |
| `observe` | Callback projecting a shared full cohort to separated training/held-out data. |

## DesignGate

`op_infer.design.DesignGate`

| Field | Contract |
| --- | --- |
| `calibration` | Reference to retained calibration evidence. |
| `design` | Name of the design whose estimator was assessed. |
| `estimator` | Reference identifying the assessed estimator. |
| `label` | pass, fail or underpowered pass. Only pass satisfies the replicated study prerequisite. |
| `model` | Name of the fitted candidate model. |

## DesignFit

`op_infer.design.DesignFit`

| Field | Contract |
| --- | --- |
| `adequate` | Explicit caller-supplied fit adequacy verdict required before scoring. |
| `diagnostics` | Retained fit diagnostic mapping, separate from the posterior and scientific reading. |
| `estimator` | Identity of the actual reporting estimator. |
| `posterior` | Caller-owned reporting fit, potentially including joint latent draws. |

## DesignReadingContext

`op_infer.design.DesignReadingContext`

| Field | Contract |
| --- | --- |
| `alternative` | Compared candidate model name. |
| `design` | Design name for this oriented paired reading. |
| `generator` | Generating model name, defining the positive orientation. |
| `replicate_id` | Planned independent cohort address; not an individual observation count. |

## DesignReading

`op_infer.design.DesignReading`

| Field | Contract |
| --- | --- |
| `diagnostics` | Finite JSON diagnostics from the declared reader; native mean/SE/unit counts remain supplied by the study. |
| `outcome` | generator, alternative, indistinguishable or failed. Failed includes unresolved/borderline or unavailable audits; indistinguishable is not equivalence. |

## DesignReadingPolicy

`op_infer.design.DesignReadingPolicy`

| Field | Contract |
| --- | --- |
| `read` | Callback receiving separate copied read-only NumPy score vectors aligned to the left unit IDs, fresh detached finite JSON settings and the paired context. Callable identity/statistical adequacy remain caller-qualified. |
| `reference` | Artifact reference identifying the declared reading callback; does not authenticate the callable or certify its statistical adequacy. |

## DesignStudy

`op_infer.design.DesignStudy`

| Field | Contract |
| --- | --- |
| `designs` | Named DesignDefinition mapping, applied to the same generated cohort for common random numbers. |
| `fit` | Callback fitting a candidate model/design to training data with its addressed key. |
| `gates` | Complete design/model calibration prerequisite mapping. |
| `generate` | Callback taking model name and separate parameter/simulation keys to generate one independent cohort. |
| `models` | Prespecified candidate/generating model names. |
| `provenance` | Scientific and execution identity binding this study and resume contract. |
| `reading_policy` | Optional provenance-bound custom reader with frozen finite JSON settings; absent selects the native reading. |
| `score` | Callback returning complete-unit predictive scores for the held-out target with a separate key. |
| `threshold_se` | Positive fixed SE multiplier for the default paired reading, not an exact testing-level guarantee. |

## DesignConfusion

`op_infer.design.DesignConfusion`

| Field | Contract |
| --- | --- |
| `adjustment` | bonferroni or absent; Bonferroni confidence is 1-(1-family_confidence)/number_of_columns. |
| `columns` | Verdict labels in column order: favor:model labels, then indistinguishable and failed. |
| `confidence` | Per-cell interval confidence, adjusted when requested. |
| `counts` | Integer matrix indexed by generating-model row and verdict column over all planned cohorts; missing records enter failed. |
| `design` | Design name summarized by this table. |
| `family_confidence` | Requested within-row family confidence before adjustment. |
| `intervals` | Matching matrix of trade-study Wilson proportion intervals at confidence. |
| `planned` | Planned cohort count per generating-model row; every count row sums to this value. |
| `rows` | Generating-model labels in row order. |