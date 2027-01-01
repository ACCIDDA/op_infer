# Operation inputs and returned values

These supplement concise source docstrings without changing hash-bound runtime source. Signatures remain in the [API](api.md); optional native scopes and actual consumer tests are in the [workflow inventory](api-coverage.md).

## simulation.StatisticalModel.simulate

<span id="simulationstatisticalmodelsimulate"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | Invalid stream declarations or forward parameter/output/layout contracts raise validation errors. Channels whose law declares any per-cell data raise ValueError before the forward runs. Callback/native exceptions propagate; no retry or filtering. |
| `Return value` | SimulationResult retaining borrowed parameters, latent outputs, per-channel random measurements, stream addresses and pipeline reference; not an immutable array snapshot. |
| `design` | ForwardDesign supplying identified execution inputs to the forward. |
| `parameters` | Native mapping with exactly the forward parameter names and declared native layouts; no implicit backend transfer. |
| `streams` | Validated SimulationStreams for the replicate; its simulation key drives the forward, while observation keys use a stream formed from simulation/observation/ followed by the hex-encoded channel name with the same seed/index. |

## simulation.StatisticalModel.sample_numpy

<span id="simulationstatisticalmodelsample_numpy"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | NumPy compatibility is a caller requirement, not a universal namespace-refusal check in StatisticalModel. Use simulate with explicitly supplied native parameters for another backend; callback/layout errors propagate and no retry occurs. |
| `Return value` | SimulationResult from one declared prior draw and simulate; arrays remain native borrowed values. |
| `design` | Identified inputs for the NumPy-compatible forward. |
| `streams` | Separate parameter and simulation/noise addresses; parameters are drawn through streams.parameters. |

## simulation.StatisticalModel.log_prob

<span id="simulationstatisticalmodellog_prob"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | Observed/mask key mismatch, or cell-data channels missing or unexpected (named in the message), raises ValueError before evaluation; a non-mapping cell_data raises TypeError. Missing or unexpected cell-data names and shapes differing from the channel's selected cells raise ValueError; non-native arrays or wrong dtype kinds raise TypeError. Native law/layout failures propagate; impossible observations may contribute negative infinity under that law. |
| `Return value` | Dictionary of per-channel native per-cell log probability terms, or one term per vector for MultinomialObservation, whose mask has that shape. Caller chooses unit/event reductions; AR1 factors require the time-axis sum for a joint marginal. |
| `cell_data` | Optional mapping from each channel whose law declares per-cell data to named native arrays; required names are mandatory, each array has the declared dtype kind and exactly the channel's selected-cell shape. Declarations, not array bytes, enter pipeline identity. |
| `design` | Identified forward execution inputs for the observation target. |
| `key` | Explicit RandomKey passed to the forward evaluation, not an instruction to draw observation noise. |
| `masks` | Optional mapping with exactly the same channel keys, each true-is-observed mask following its observation law; absent delegates the law’s unmasked scoring. |
| `observed` | Mapping whose keys exactly match all declared observation channel names; values use each law’s native broadcast layout. |
| `parameters` | Native parameter mapping consumed by the forward. |

## adapters.op.fixed_forward_settings_reference

<span id="adaptersopfixed_forward_settings_reference"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | This helper serializes validated settings and does not invoke the optional compiler or engine. Input/JSON serialization failures propagate; actual optional planner imports belong to the mesh-reference helper. |
| `Return value` | ArtifactReference of serialized solver settings; no planned step arrays or actual result values. Empty impulse_times is omitted to preserve legacy identity bytes; nonempty impulses bind post-event observation phase. Dynamic settings use a separate reference kind. |
| `settings` | Validated FixedForwardSettings containing the declared method, output times, step/work bounds, dtype and optional impulses, or DynamicFixedForwardSettings containing the output count, substeps per interval, method, loop, dtype and work bound. |

## adapters.op.fixed_forward_mesh_reference

<span id="adaptersopfixed_forward_mesh_reference"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | Static planning invokes the optional engine and raises ValueError if requested setup exceeds max_internal_steps; it does not solve the ODE. Dynamic settings invoke no engine planner. |
| `Return value` | ArtifactReference of actual engine-planned per-output-interval step tuples and requested observation times; event declarations bind post-event observation phase. Dynamic settings reference the equal-substep rule and output count, never time values, and declare that time derivatives include mesh motion. |
| `settings` | Validated output-time grid, maximum step and explicit setup step budget, with optional impulse boundaries; or dynamic-time settings. |

## adapters.op.compiled_observation_reference

<span id="adaptersopcompiled_observation_reference"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | Structural-reference construction errors propagate. A content reference does not authenticate callback behavior or certify a selected observation law. |
| `Return value` | ArtifactReference binding structural identity, supplied ordered names and stored-nodes/no-interpolation declaration; no measurement likelihood, observed data or output arrays are included. |
| `compiled` | Compiler object accepted by structural_model_reference; the resulting identity binds the structural model. |
| `output_names` | Caller-supplied ordered latent-output selection on stored solver nodes. This helper hashes names without checking their existence or evaluating outputs; compiled_forward validates its selection separately. |

## gates.GateSet.evaluate

<span id="gatesgatesetevaluate"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | Missing file raises FileNotFoundError; changed specification/context raises ValueError before callback. Evaluator exceptions propagate and cannot produce a successful record. |
| `Return value` | GateRecord retaining one finite-or-unavailable outcome per criterion in specification order; original nonfinite inputs become None rather than being preserved raw. Readability, pass and statuses are derived. |
| `context` | Expected evidence context, required to equal the saved specification context. |
| `evaluator` | Callback receiving the declared RandomKey and returning a mapping from metric names to finite scalars or None. The callback owns RNG lowering and all stochastic diagnostics; do not ignore the key or depend on mutable external RNG state. |
| `evidence` | Reference identifying exact diagnostic input artifacts; caller retains their actual payloads. |
| `path` | Existing saved GateSet specification, loaded and compared with self before the callback. |
| `remedies` | One remedy reference or None per precondition, checked and retained with the result. |
| `upstream` | Complete upstream records in declared precondition order, checked before the callback. |

## adapters.sbi.save_npe

<span id="adapterssbisave_npe"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | Provenance/runtime mismatch, native serialization or filesystem errors propagate; temporary files are removed, and a failed replacement does not authorize relabeling another snapshot. |
| `Return value` | None; saves state tensors and primitive metadata, not a pickled estimator. This inference snapshot is distinct from a resumable training checkpoint. |
| `fit` | Native fit with exact settings/runtime provenance and current tensor state. |
| `path` | Inference-snapshot destination; parent directories are created. A sibling temporary tensor file is atomically replaced into the destination, replacing an existing snapshot. |

## adapters.sbi.load_npe

<span id="adapterssbiload_npe"></span>

| Input or result | Contract |
| --- | --- |
| `Failures` | Schema, provenance/runtime/settings or tensor-state integrity mismatches raise ValueError; native load/filesystem errors propagate. A matching digest does not establish calibration. |
| `Return value` | Reconstructed NpeFit with native estimator in evaluation mode on its declared available device; not a resumed training optimizer. |
| `expected` | Independently supplied complete Provenance required to match saved settings, scientific identity and exact runtime. |
| `path` | Tensor-only inference snapshot read with weights_only=True and initial CPU placement. |