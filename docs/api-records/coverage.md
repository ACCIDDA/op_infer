# Coverage record fields

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## CoverageRule

`op_infer.coverage.CoverageRule`

| Field | Contract |
| --- | --- |
| `lower` | Inclusive empirical-coverage lower bound in [0,1], no greater than nominal. |
| `name` | Identifier of an estimand/nominal-level criterion. |
| `nominal` | Declared calibrated coverage probability strictly between zero and one. |
| `upper` | Inclusive empirical-coverage upper bound in [0,1], no smaller than nominal. Bounds are declared before the fixed replicate bank. |