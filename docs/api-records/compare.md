# compare record fields

These contracts supplement generated signatures. This module provides core orchestration; native fit/scoring callback dependencies remain caller-owned. Retain failed attempts and original inputs. See the [capabilities and execution map](../capabilities.md) and [API workflow inventory](../api-coverage.md).

## UnitPredictiveScores

`op_infer.compare.UnitPredictiveScores`

| Field | Contract |
| --- | --- |
| `target` | Common observable/window scoring target reference required for comparison. |
| `unit_ids` | Unique IDs aligning the value vector across models; input order may differ. |
| `unit_kind` | independent_unit or independent_cluster; the caller qualifies the independence assumption. |
| `values` | Borrowed one-dimensional ArrayLike of shape (n_units,), one caller-computed held-out log predictive density per declared independent unit/cluster; the frozen container does not copy mutable values. |

## PredictiveContrast

`op_infer.compare.PredictiveContrast`

| Field | Contract |
| --- | --- |
| `mean_delta` | Mean paired generator-minus-alternative log score, or absent when comparison is unavailable. |
| `n_units` | Total declared paired unit count, with no nonfinite units discarded. |
| `nonfinite_units` | Number of units having a nonfinite score on either side; any such unit makes this comparison unavailable. |
| `outcome` | generator, alternative, indistinguishable or failed under the fixed reading rule. |
| `reason` | Optional explanation of a failed or unavailable comparison. |
| `se_delta` | Empirical standard error of paired unit differences, or absent when unavailable; no exact testing-level guarantee. |

## ThreeValuedContrast

`op_infer.compare.ThreeValuedContrast`

| Field | Contract |
| --- | --- |
| `audited` | Whether the caller supplied a stability-audit outcome, distinct from whether the contrast is separated. |
| `favours` | Side with larger mean score for separated or borderline readings; otherwise absent. |
| `mean_delta` | Mean generator-minus-alternative paired log score when assessable. |
| `n_units` | Total paired independent unit/cluster count. |
| `nonfinite_units` | Count of units with nonfinite scores on either side; no finite-subset replacement. |
| `reading` | separated, borderline, tied or not_assessable under the declared practical-floor and multiplicity rule. |
| `reason` | Optional explanation of a non-assessable or stability-limited result. |
| `se_delta` | Empirical SE of paired differences when assessable. |
| `separated_bound` | Fixed threshold max(floor,z_multiplicity*se_delta), or absent when not assessable. |
| `tied_bound` | Fixed threshold max(floor,z_base*se_delta), or absent when not assessable. |