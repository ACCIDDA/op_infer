# Simulation record fields

Frozen containers borrow native arrays: they do not create immutable data snapshots or transfer arrays between backends. See [statistical models](../statistical-models.md) and `tests/test_simulation.py`.

## ObservationChannel

`op_infer.simulation.ObservationChannel`

| Field | Contract |
| --- | --- |
| `latent_output` | Name of a declared forward output consumed by this channel. |
| `model` | ObservationModel implementing the declared sampling and scoring law; its reference and any per-cell data declaration enter pipeline identity. |
| `name` | Unique nonempty measurement-channel name used to address its observation-noise stream. |

## SimulationResult

`op_infer.simulation.SimulationResult`

| Field | Contract |
| --- | --- |
| `latent` | Borrowed native outputs keyed by declared forward-output names. |
| `measurements` | Native random measurements keyed by channel names, separate from latent values. |
| `parameters` | Borrowed mapping of native parameter arrays used by the forward. |
| `pipeline` | ArtifactReference identifying ordered pipeline declarations and execution provenance; it is not a digest of these result arrays. |
| `streams` | Addressed parameter, simulation and related random-stream declarations for this replicate. |

## StatisticalModel

`op_infer.simulation.StatisticalModel`

| Field | Contract |
| --- | --- |
| `channels` | Nonempty tuple of unique observation channels selecting declared latent outputs. Per-cell log probabilities need a caller-chosen unit/event reduction. |
| `forward` | Identified ForwardModel with parameter/output layout and provenance. |
| `prior` | Ordered JointPrior whose identity and parameter order must match forward provenance. |