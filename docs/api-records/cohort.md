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
| `times` | Copied finite one-dimensional measurement times, one per row. |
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
| `times` | Read-only per-channel arrays of finite nondecreasing times with shape (units, channel size). |
| `values` | Read-only numeric per-channel measurements with NaN padding. |
| `masks` | Read-only boolean per-channel arrays; true means the cell is observed. |
| `cell_data` | Read-only per-channel columns aligned to the measurements; padding is ignored through the mask. |

## UnitTimes

`op_infer.cohort.UnitTimes`

| Field | Contract |
| --- | --- |
| `times` | Read-only merged grid of finite nondecreasing times with shape (units, sum of channel sizes). |
| `positions` | Read-only integer indices selecting each channel from the merged grid, with shape (units, channel size). |
