# Mixtures record fields

These tables supplement the generated signatures. Records retain unsuccessful work; numerical adequacy and support remain separately qualified. See the [unit integration guide](../unit-integration.md), [multistart guide](../multistart-proposals.md) and [geometry guide](../development-geometry.md).

## ConstructionRecord

`op_infer.mixtures.ConstructionRecord`

| Field | Contract |
| --- | --- |
| `identity` | Caller-assigned unique construction-attempt identity, including failed and excluded attempts. |
| `normalization` | Caller-qualified normalization declaration required for a retained proposal; this text does not numerically verify normalization. |
| `proposal_identity` | Identity of the candidate proposal; absent for failed construction and required for retained or excluded candidates. |
| `reason` | Nonempty explanation required for failure or exclusion; optional for a retained construction. |
| `status` | retained, failed or excluded. Excluded candidates must not remain active mixture components. |
| `support` | Caller-qualified proposal-support declaration required for retention; search bounds do not truncate a Gaussian proposal. |

## DevelopmentBinding

`op_infer.mixtures.DevelopmentBinding`

| Field | Contract |
| --- | --- |
| `draw_count` | Original planned node count, including nodes that did not yield finite target contributions. |
| `draw_digest` | Digest retained by the original importance evaluation for its native nodes. |
| `draw_identity` | Declared identity of the original node bank. |
| `fitting_identity` | Identity of the development-only fitting operation. |
| `identity` | Identity of the development bank, distinct from the fitting-operation identity. |
| `original_proposal_identity` | Identity of the sampling proposal for the original bank; fitting does not relabel its sampling law. |
| `receipt_identity` | Caller-owned receipt binding the development operation; a declaration does not prove stream independence. |
| `replicate_identity` | Original evaluation replicate identity. |
| `runtime` | Tuple of runtime name/value pairs, including module SHA-256, Python and distribution versions. |
| `sampling_scheme` | Declared node-generation scheme, retained without treating dependent nodes as independent replicates. |
| `target_identity` | Identity of the target used to evaluate the original development bank. |

## FrozenImportanceMixture

`op_infer.mixtures.FrozenImportanceMixture`

| Field | Contract |
| --- | --- |
| `components` | Ordered tuple of normalized ImportanceProposal callbacks. Tuple ownership does not freeze callback closures. |
| `constructions` | Complete tuple of uniquely identified retained, failed and excluded attempts; each active component must have exactly one retained construction. |
| `defensive_component` | Identity of the declared defensive component among components; support remains caller-qualified. |
| `development` | Optional original-bank fitting binding; absent for a mixture frozen without development fitting. |
| `dimension` | Positive number of integration coordinates per node. |
| `floors` | Positive componentwise lower probability bounds, with matching length and sum at most one. |
| `measure_identity` | Nonempty identity of the common integration coordinates and base measure. |
| `weights` | Fixed normalized probabilities in component order; every probability must meet its declared positive floor. |

## MixtureWeightFit

`op_infer.mixtures.MixtureWeightFit`

| Field | Contract |
| --- | --- |
| `binding` | Original development-bank and fitting-operation binding. |
| `evaluations` | Native optimizer objective-evaluation count when available. |
| `ftol` | Native objective convergence tolerance supplied to the optimizer. |
| `initial` | Original frozen mixture before development-only weight fitting. |
| `iterations` | Native optimizer iteration count when available. |
| `maxiter` | Prospectively fixed native optimizer iteration limit. |
| `mixture` | Replacement frozen mixture on successful fitting; absent on unreadable or failed fitting. |
| `native_message` | Native optimizer message when available. |
| `native_status` | Raw native optimizer status code when available; absent if fitting did not reach that stage. |
| `native_weights` | Raw native optimizer weights when available, retained even when rejected; no silent projection supplies an accepted fit. |
| `objective` | Final development cross-entropy objective when available; not an independent evaluation result. |
| `reason` | Explanation of an unreadable or failed outcome, or optional successful-outcome context. |
| `status` | fitted, unreadable or failed. Only fitted outcomes supply a replacement mixture. |

## Declaration methods

`FrozenImportanceMixture.metadata()` returns canonical declarations without callbacks. Its `identity` property hashes ordered declarations as canonical JSON; neither authenticates callback code or closure immutability. `examples/defensive_mixture.py` constructs the mixture, while `tests/test_mixtures.py` checks fixed metadata, changed declarations and fitting outcomes.
