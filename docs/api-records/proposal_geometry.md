# Proposal geometry record fields

These tables supplement the generated signatures. Records retain unsuccessful work; numerical adequacy and support remain separately qualified. See the [unit integration guide](../unit-integration.md), [multistart guide](../multistart-proposals.md) and [geometry guide](../development-geometry.md).

## MixtureGeometryFit

`op_infer.proposal_geometry.MixtureGeometryFit`

| Field | Contract |
| --- | --- |
| `binding` | Original development bank and fitting-operation identities; evaluation data are not a fitting bank. |
| `derivative_method` | Declared derivative implementation used during fitting, such as analytic gradients. |
| `elapsed_seconds` | Elapsed fitting wall time in seconds, including unsuccessful work. |
| `final_objective` | Accepted final objective when available; absent after unreadable or failed fitting, including a finite native result refused by bounds or floor checks. |
| `gradient_calls` | Number of gradient callback evaluations, separate from objective calls. |
| `initial_objective` | Objective at the initial geometry when available, in the recorded objective convention. |
| `log_objective_offset` | For log_second_moment, twice the maximum development target log value; add this offset to stored centred initial/final objectives to recover the uncentred log second moment. Zero for cross_entropy. |
| `mixture` | Frozen fitted mixture on success; absent for failed or unreadable outcomes. |
| `native_status` | Native optimizer status code when available. |
| `objective` | Declared development objective: cross-entropy or log second moment, evaluated under the original bank sampling law. |
| `objective_calls` | Number of persisted objective evaluations, including failed evaluations recorded before refusal; the rejected call beyond the fixed work cap is not counted. |
| `reason` | Retained native outcome or refusal explanation. |
| `status` | fitted, unreadable or failed; only fitted outcomes supply a replacement mixture. |