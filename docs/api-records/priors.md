# Priors record fields

Scalar laws use their declared native support and density coordinates. Declarations are immutable; native lowerings require their optional libraries. See [statistical models](../statistical-models.md). `tests/test_priors.py` checks sampling and independent native density comparisons.

## Normal

`op_infer.priors.Normal`

| Field | Contract |
| --- | --- |
| `family` | Fixed discriminator normal. |
| `loc` | Finite Normal mean in parameter coordinates. |
| `scale` | Positive Normal standard deviation, not variance. |

## LogNormal

`op_infer.priors.LogNormal`

| Field | Contract |
| --- | --- |
| `family` | Fixed discriminator lognormal. |
| `loc` | Mean of the underlying Normal logarithm. |
| `scale` | Positive standard deviation of the underlying Normal logarithm. |

## Uniform

`op_infer.priors.Uniform`

| Field | Contract |
| --- | --- |
| `family` | Fixed discriminator uniform. |
| `high` | Finite exclusive upper support endpoint, strictly greater than low. |
| `low` | Finite inclusive lower support endpoint. |

## Gamma

`op_infer.priors.Gamma`

| Field | Contract |
| --- | --- |
| `concentration` | Positive shape parameter; mean is concentration/rate. |
| `family` | Fixed discriminator gamma. |
| `rate` | Positive inverse-scale parameter, not the SciPy scale. |

## Beta

`op_infer.priors.Beta`

| Field | Contract |
| --- | --- |
| `concentration0` | Positive second shape parameter on support [0,1]. |
| `concentration1` | Positive first shape parameter; mean is concentration1/(concentration1+concentration0). |
| `family` | Fixed discriminator beta. |

## PriorParameter

`op_infer.priors.PriorParameter`

| Field | Contract |
| --- | --- |
| `distribution` | Immutable scalar distribution declaration for each independent coordinate. |
| `name` | Unique named site using the declared identifier syntax. |
| `shape` | Tuple of positive event-axis sizes; empty denotes a scalar. Every cell is iid; sample_shape supplies leading draw axes. |

## JointPrior

`op_infer.priors.JointPrior`

| Field | Contract |
| --- | --- |
| `parameters` | Nonempty ordered tuple of independent named declarations; names and order define the native site layout. |
| `schema_version` | Integer serialization schema version, currently 1; distinct from the distribution version. |