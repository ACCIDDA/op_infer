# Hierarchy record fields

Extreme exponentiation may overflow or underflow to zero; retain either numerical failure rather than filtering draws.

Decoded arrays preserve native graphs and batch axes, with individuals on the last axis. Extreme maps may overflow; failure must remain visible. See [hierarchical priors](../hierarchical-priors.md) and `tests/test_hierarchy.py`.

## NormalHierarchy

`op_infer.hierarchy.NormalHierarchy`

| Field | Contract |
| --- | --- |
| `family` | normal for an affine non-centred map or lognormal for its exponential; see CorrelatedNormalHierarchy for correlated effects. |
| `location` | Normal hyperprior on population location; logarithmic location for lognormal effects. |
| `log_scale` | Normal hyperprior on the logarithm of population standard deviation. |
| `name` | Identifier prefix for location, log-scale and standard-Normal individual sites. |
| `size` | Positive number of individual effects on the final decoded axis. |

## CorrelatedEffect

`op_infer.hierarchy.CorrelatedEffect`

| Field | Contract |
| --- | --- |
| `family` | normal, or lognormal to exponentiate the effect. |
| `location` | Normal hyperprior on the population location; logarithmic for lognormal effects. |
| `log_scale` | Normal hyperprior on the logarithm of the population standard deviation. |
| `name` | Identifier used in latent site names; unique within the hierarchy. |

## CorrelatedNormalHierarchy

`op_infer.hierarchy.CorrelatedNormalHierarchy`

| Field | Contract |
| --- | --- |
| `concentration` | Positive LKJ concentration; 1 is uniform over correlation matrices. |
| `effects` | At least two CorrelatedEffect declarations; their order is the last decoded axis. |
| `name` | Identifier prefix for every latent site. |
| `size` | Positive number of individuals on the second-to-last decoded axis. |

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