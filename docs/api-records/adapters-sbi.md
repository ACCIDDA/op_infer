# adapters.sbi record fields

These contracts supplement generated signatures. Native operations require the declared optional extra; a skipped core test is not native qualification. Retain failed attempts and original inputs. See the [capabilities and execution map](../capabilities.md) and [API workflow inventory](../api-coverage.md).

## NpeSettings

`op_infer.adapters.sbi.NpeSettings`

| Field | Contract |
| --- | --- |
| `batch_size` | Training batch size, at least two simulations. |
| `device` | cpu or an explicit cuda:index declaration. Availability and qualification must be verified; documentation does not certify GPU execution. |
| `embedding_dim` | Positive dimension of the aggregated cohort embedding. |
| `feature_dim` | Positive feature count per present unit; a present unit cannot contain a partially NaN feature row. |
| `hidden_features` | Positive hidden-layer width used by the embedding and native density architecture. |
| `key` | Addressed training randomness; ensemble members require distinct effective seeds. |
| `latent_dim` | Positive dimension of the per-unit learned latent representation. |
| `learning_rate` | Positive finite optimizer learning rate. |
| `mask_probability` | Probability in [0,1] of training-time whole-unit masking, separate from within-unit missing observations. |
| `max_epochs` | Positive fixed maximum training epoch count. |
| `model` | Supported native density architecture discriminator, currently maf. |
| `n_max` | Positive maximum number of whole design units in the padded cohort. |
| `num_transforms` | Number of native masked autoregressive transforms; at least two for two or more parameters. |
| `parameter_names` | Distinct nonempty names in the scalar parameter-vector order; no implicit bounded-coordinate transform. |
| `stop_after_epochs` | Positive native validation early-stopping patience in epochs. |
| `validation_fraction` | Fraction strictly between zero and one reserved for native validation. |

## NpeFit

`op_infer.adapters.sbi.NpeFit`

| Field | Contract |
| --- | --- |
| `epochs` | Native completed training epoch count. |
| `estimator` | Borrowed native trained density estimator; the frozen container does not make its weights immutable. |
| `n_simulations` | Number of aligned simulations in the supplied training bank. |
| `provenance` | Fit-bound model, design, prior, code, settings and native runtime declarations; not a calibration verdict. |
| `settings` | Exact architecture, training and device controls used by this fit. |

## NpeEnsemble

`op_infer.adapters.sbi.NpeEnsemble`

| Field | Contract |
| --- | --- |
| `members` | Nonempty immutable tuple of equal-weight fits, sharing scientific provenance and settings except training key. These members are seeds, not MCMC chains. |