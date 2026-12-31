# Cohort record fields

See [channels per unit](../unit-channels.md) for alignment, scoring and encoding.

## ChannelLayout

`op_infer.cohort.ChannelLayout`

| Field | Contract |
| --- | --- |
| `name` | Unique nonempty channel name shared by the records, masks and observation model. |
| `size` | Positive maximum number of measurements per unit on this channel. |

## ChannelRecords

`op_infer.cohort.ChannelRecords`

| Field | Contract |
| --- | --- |
| `units` | Unit identifier for each measurement row; repeated identifiers are allowed. |
| `times` | Copied finite float64 measurement times, one per row; conversion must preserve numeric values exactly. |
| `values` | Copied numeric measurement values, one per row; omit missing measurements. |
| `cell_data` | Copied numeric columns such as censoring status and limits, with one entry per row; interpretation belongs to the observation law. |

## CohortLayout

`op_infer.cohort.CohortLayout`

| Field | Contract |
| --- | --- |
| `units` | Distinct nonempty unit identifiers in the order used by every aligned array. |
| `channels` | Ordered distinct channel declarations, each fixing its padded measurement count. |

## UnitCohort

`op_infer.cohort.UnitCohort`

| Field | Contract |
| --- | --- |
| `layout` | Explicit unit order, channel order and padded sizes for this cohort. |
| `times` | Read-only float64 per-channel arrays of finite nondecreasing times with shape (units, channel size); lossy conversions are refused. |
| `values` | Read-only float64 per-channel measurements with NaN padding; lossy conversions are refused. |
| `masks` | Read-only boolean per-channel arrays; true means the cell is observed. |
| `cell_data` | Read-only per-channel columns preserving numeric dtypes and aligned to the measurements; padding is ignored through the mask. Selected observed feature columns must convert exactly to float64. |

## UnitTimes

`op_infer.cohort.UnitTimes`

| Field | Contract |
| --- | --- |
| `times` | Read-only float64 merged grid of finite nondecreasing times with shape (units, sum of channel sizes); lossy conversions are refused. |
| `positions` | Read-only integer indices selecting each channel from the merged grid, with shape (units, channel size). |
