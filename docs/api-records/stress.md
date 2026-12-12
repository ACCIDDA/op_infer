# Stress record fields

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## StressSpec

`op_infer.stress.StressSpec`

| Field | Contract |
| --- | --- |
| `description` | Caller explanation of the generator perturbation; included in immutable run identity. |
| `name` | Portable perturbation identifier, distinct from its control run. |
| `settings` | JSON-serializable plain-Python generator settings; record() returns a dict copy but does not deep-freeze nested callback state. |