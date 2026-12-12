# adapters.arviz record fields

These contracts supplement generated signatures. Native operations require the declared optional extra; a skipped core test is not native qualification. Retain failed attempts and original inputs. See the [capabilities and execution map](../capabilities.md) and [API workflow inventory](../api-coverage.md).

## DiagnosticValue

`op_infer.adapters.arviz.DiagnosticValue`

| Field | Contract |
| --- | --- |
| `method` | Named native method: rank R-hat, bulk ESS or tail ESS. |
| `reason` | Absent for an available result; nonempty explanation otherwise. |
| `status` | available, unavailable or undefined; no adequacy threshold is applied. |
| `value` | Finite positive result when available; otherwise absent. Absolute ESS can exceed the draw count for antithetic samples. |

## DiagnosticComponent

`op_infer.adapters.arviz.DiagnosticComponent`

| Field | Contract |
| --- | --- |
| `bulk_ess` | Native absolute bulk effective sample size outcome. |
| `index` | Tuple of event-coordinate positions in the original named event dimensions, empty for a scalar. |
| `nonfinite_values` | Number of nonfinite input cells for this event component, or absent when host conversion is unavailable. |
| `rank_rhat` | Native rank-normalized split/folded R-hat outcome. |
| `tail_ess` | Native absolute tail effective sample size outcome at the fixed tail probabilities. |

## DiagnosticQuantity

`op_infer.adapters.arviz.DiagnosticQuantity`

| Field | Contract |
| --- | --- |
| `components` | All event elements in coordinate order, including unavailable or undefined outcomes; no failed element is dropped. |
| `content` | ArtifactReference hashing the original host copy before float64 calculation; absent after failed conversion. |
| `dims` | Original named event dimensions, excluding chain/seed and draw axes. |
| `host_dtype` | Original host-copy dtype, or absent if conversion failed. |
| `name` | Selected reported variable name. |
| `source_dtype` | Declared native source dtype before host transfer. |

## MCMCDiagnostics

`op_infer.adapters.arviz.MCMCDiagnostics`

| Field | Contract |
| --- | --- |
| `backend_versions` | Exact installed backend names and versions. |
| `coordinates` | Original named coordinates, including the original sample and draw axes. |
| `definition` | Caller reference defining reported or aligned transformations. |
| `diagnostic_dtype` | float64 diagnostic computation dtype, separate from source and host dtypes. |
| `implementation` | Native implementation discriminator arviz_stats.base.array_stats. |
| `implementation_reference` | Content reference identifying the diagnostic implementation. |
| `provenance` | Posterior scientific and execution provenance. |
| `quantities` | Nonempty distinct named quantities with every event component retained. |
| `relative_ess` | False: ESS values are absolute, not divided by draw count. |
| `sample_axis` | chain or seed; retains their distinction rather than inventing independent chains. |
| `schema_version` | Integer diagnostic serialization schema, currently 1. |
| `tail_probabilities` | Fixed tail ESS quantiles (0.05, 0.95). |