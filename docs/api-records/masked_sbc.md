# Masked sbc record fields

These tables supplement generated signatures. Planned attempts and missing/failed outcomes remain explicit; a short worked example does not establish application calibration or power. See the [workflow inventory](../api-coverage.md) for executable sources and optional dependencies.

## MaskedUnit

`op_infer.masked_sbc.MaskedUnit`

| Field | Contract |
| --- | --- |
| `name` | Ordered unit name on the observation first axis. |
| `stratum` | Declared sampling stratum for this unit. |

## MaskedSBCPlan

`op_infer.masked_sbc.MaskedSBCPlan`

| Field | Contract |
| --- | --- |
| `replicate_ids` | Complete fixed bank of unique planned replicate addresses. |
| `seed` | Nonnegative addressed RNG seed below 2**128. |
| `stratum` | Optional restriction to eligible observed units in one stratum; modulo allocation is shard-order independent but arbitrary ID subsets need not balance units. |
| `units` | Complete ordered tuple of named units declared before shards. |

## MaskedSBCExecution

`op_infer.masked_sbc.MaskedSBCExecution`

| Field | Contract |
| --- | --- |
| `contract` | Independently retainable full-bank artifact reference. |
| `failed` | Number of unsuccessful requested replicate outcomes, retained in planned denominators rather than dropped. |
| `requested` | Number of replicate IDs requested in this invocation, including unsuccessful attempts. |
| `resumed` | Number of matching existing replicate records reused without recomputation. |
| `written` | Number of new replicate records written by this invocation. |