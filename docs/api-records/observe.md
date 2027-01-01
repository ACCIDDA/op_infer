# Observe record fields

Masks use true for observed cells. IID, binned and per-cell censored laws return per-cell terms; the multinomial law returns one term per vector of counts; AR1 factors require the final time-axis sum to obtain a joint marginal density and are not independent LOO units. See [statistical models](../statistical-models.md), [AR1](../ar1-observations.md) and [curvature qualification](../censoring-curvature.md). Native observation tests compare the actual laws across NumPy, JAX and Torch.

## IIDObservation

`op_infer.observe.IIDObservation`

| Field | Contract |
| --- | --- |
| `concentration` | Positive NB2 dispersion k (variance mu plus mu squared divided by k), or beta-binomial concentration k (alpha=p times k, beta=(1-p) times k). |
| `family` | One of the qualified iid observation families; parameters retain family-specific meaning. |
| `lower_limit` | Optional finite Normal left-censoring limit; the limit scores probability mass rather than a density. Other families reject censoring. |
| `offset` | Finite intercept of the affine latent-to-observation map. |
| `scale` | Positive measurement SD for Normal or log-SD for LogNormal; not a variance. |
| `sensitivity` | Probability of a positive Bernoulli measurement when the true state is positive. |
| `slope` | Finite coefficient of that affine map; the mapped value has the selected family mean/probability/log-location interpretation. |
| `specificity` | Probability of a negative Bernoulli measurement when the true state is negative. |
| `trials` | Nonnegative integer binomial or beta-binomial trial count. |
| `upper_limit` | Optional finite Normal right-censoring limit, strictly above a supplied lower limit; absent means no upper censoring. |

## BinnedNormalObservation

`op_infer.observe.BinnedNormalObservation`

| Field | Contract |
| --- | --- |
| `cutpoints` | Nonempty strictly increasing finite measurement-coordinate thresholds. K thresholds define integer codes 0 through K, left-closed/right-open interior intervals and infinite end tails. |
| `offset` | Finite intercept of mean=offset+slope*latent. |
| `scale` | Positive Normal measurement standard deviation. |
| `slope` | Finite latent coefficient in the Normal measurement mean. |

## CensoredNormalObservation

`op_infer.observe.CensoredNormalObservation`

| Field | Contract |
| --- | --- |
| `offset` | Finite intercept of mean=offset+slope*latent. |
| `scale` | Positive static Normal measurement standard deviation; log_prob may override it with a native traced array. |
| `slope` | Finite latent coefficient in the Normal measurement mean. Status codes and per-cell limits are scoring-time data, not fields; channels must route them as declared required cell data. |

## CensoredStudentTObservation

`op_infer.observe.CensoredStudentTObservation`

| Field | Contract |
| --- | --- |
| `df` | Fixed degrees of freedom between 0.1 and 1e6. Smaller values give heavier tails; there is no traced override. |
| `offset` | Finite intercept of location=offset+slope*latent. |
| `scale` | Positive static scale, which is not the standard deviation: that is scale*sqrt(df/(df-2)) for df above 2 and infinite otherwise. log_prob may override it with a native traced array. |
| `slope` | Finite latent coefficient in the location. Status codes and per-cell limits are scoring-time data, as for CensoredNormalObservation. |

## MultinomialObservation

`op_infer.observe.MultinomialObservation`

| Field | Contract |
| --- | --- |
| `concentration` | Optional Dirichlet-multinomial concentration k between 1e-6 and 1e12: each variance is the multinomial one times (total+k)/(1+k). Absent means no overdispersion. log_prob may override a supplied value with a native traced array. |
| `trials` | Optional nonnegative total. With it, vectors of counts with another total are impossible and sampling draws this total. Without it, the law is conditional on the total of each observed vector, and sampling needs totals. |

## AR1NormalObservation

`op_infer.observe.AR1NormalObservation`

| Field | Contract |
| --- | --- |
| `offset` | Finite intercept of the marginal/latent mean offset+slope*latent; conditional factors additionally include the previous observed residual over its original time gap. |
| `rho` | Fixed stationary lag-one residual correlation strictly between -1 and 1 on the equally spaced final-axis grid. |
| `scale` | Positive marginal residual SD; innovation SD is scale*sqrt(1-rho²). |
| `slope` | Finite latent coefficient in mean=offset+slope*latent. Missing cells are marginalized over original time gaps. |