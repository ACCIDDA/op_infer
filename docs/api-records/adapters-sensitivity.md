# adapters.sensitivity record fields

These contracts supplement generated signatures. Native operations require the declared optional extra; a skipped core test is not native qualification. Retain failed attempts and original inputs. See the [capabilities and execution map](../capabilities.md) and [API workflow inventory](../api-coverage.md).

## SensitivityValue

`op_infer.adapters.sensitivity.SensitivityValue`

| Field | Contract |
| --- | --- |
| `method` | Nonempty name identifying the native calculation. |
| `reason` | Nonempty explanation for undefined status, absent for available status. |
| `status` | available or undefined; this is not an inference-adequacy decision. |
| `value` | Finite result for available status, otherwise absent. |

## PowerSensitivityRecord

`op_infer.adapters.sensitivity.PowerSensitivityRecord`

| Field | Contract |
| --- | --- |
| `alphas` | Ordered perturbation powers (lower, upper), satisfying 0 < lower < 1 < upper. |
| `backend_versions` | Exact native backend names and versions. |
| `controls` | Reference binding the declared perturbation controls. |
| `definition` | Caller reference identifying the component, coordinates and density base measure. |
| `implementation` | Content reference identifying the native adapter implementation. |
| `log_component` | Content reference for the original log prior or log likelihood component array. |
| `log_component_dtype` | Original log component array dtype. |
| `lower_raw_tail` | Raw tail diagnostic at the lower perturbation. |
| `lower_weights` | Content reference for actual retained lower-perturbation native weights, including undefined nonfinite or empty outcomes. |
| `quantity` | Content reference for the original selected quantity array. |
| `quantity_dtype` | Original selected quantity array dtype. |
| `relative_efficiency` | Positive relative-efficiency control for native smoothing. |
| `sample_shape` | Original aligned (chain, draw) shape: at least one chain, four draws per chain and 25 total draws, without filtering. |
| `sensitivity` | Native power-scaling sensitivity outcome; not a thresholded adequacy judgment. |
| `upper_raw_tail` | Raw tail diagnostic at the upper perturbation. |
| `upper_weights` | Content reference for actual retained upper-perturbation native weights, including undefined nonfinite or empty outcomes. |

## PowerSensitivityResult

`op_infer.adapters.sensitivity.PowerSensitivityResult`

| Field | Contract |
| --- | --- |
| `lower_weights` | Owned read-only float64 native lower-perturbation smoothed weights. Undefined native outcomes can retain nonfinite or empty arrays; inspect record.sensitivity.status before use. |
| `record` | Content-bound diagnostic record; this helper does not refit or write input artifacts. |
| `upper_weights` | Owned read-only float64 native upper-perturbation smoothed weights. Undefined native outcomes can retain nonfinite or empty arrays; inspect record.sensitivity.status before use. |