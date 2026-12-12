# Hierarchy record fields

Extreme exponentiation may overflow or underflow to zero; retain either numerical failure rather than filtering draws.

Decoded arrays preserve native graphs and batch axes, with individuals on the last axis. Extreme maps may overflow; failure must remain visible. See [hierarchical priors](../hierarchical-priors.md) and `tests/test_hierarchy.py`.

## NormalHierarchy

`op_infer.hierarchy.NormalHierarchy`

| Field | Contract |
| --- | --- |
| `family` | normal for an affine non-centred map or lognormal for its exponential; not a correlated hierarchy. |
| `location` | Normal hyperprior on population location; logarithmic location for lognormal effects. |
| `log_scale` | Normal hyperprior on the logarithm of population standard deviation. |
| `name` | Identifier prefix for location, log-scale and standard-Normal individual sites. |
| `size` | Positive number of individual effects on the final decoded axis. |

## PopulationEstimate

`op_infer.hierarchy.PopulationEstimate`

| Field | Contract |
| --- | --- |
| `count` | Total number of retained binary draws, at least two; no filtering or retry. |
| `draws` | Caller-supplied artifact reference identifying population draws. |
| `error` | Monte Carlo ErrorComponent retaining controls and actual indicator evidence; zero empirical variance does not establish zero error. |
| `estimate` | Mean of the fixed one-dimensional iid binary indicator bank. |
| `mcse` | Empirical sample standard deviation divided by square root of count; an estimated SE, not a guaranteed error bound. |
| `observable` | Artifact reference identifying the binary population observable. |