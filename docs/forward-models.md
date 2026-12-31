# Identified forward models

The core `ForwardModel` protocol maps `(theta, design, key)` to **named latent
outputs**, with ordered parameter/output declarations and shared `Provenance`.
`CallableForward` adapts a plain function; `ForwardDesign` carries the design's
independently supplied `ArtifactReference` beside borrowed native inputs. The
callback receives `(theta, design.inputs, key)` unchanged. No parameter sampling
or statistical observation noise is implicit. Use `SimulationStreams.parameters`
for parameter draws and `.simulation` for the forward call.

Callables declare their own model-content manifest. The library does not infer
identity from callable names, repr, bytecode or captured values. A reference
is content bookkeeping, not evidence that supplied arrays or callbacks match
their labels. Keep borrowed inputs immutable and verify persisted bytes before
reuse. Changed design identity, missing/extra parameters and changed output names
or order fail explicitly. Native values and graphs are not copied to host.

## Compiler and fixed-engine adapter

`adapters.op.compiled_forward` binds an existing compiled model, an initial-state
factory and selected compiled observables to OP Engine's public functional
`fixed_explicit_step` kernels and namespace loop adapters. No numerical method is
reimplemented. The first supported subset is deterministic fixed Euler, Heun,
RK4 and DOPRI5 in natural coordinates, without operators, history, input tables
or gauge fixing. Static state maps require the explicit opt-in described below.
Live adaptive, stochastic, steady-state and provider adapters need separate
qualification.

`FixedForwardSettings` declares static observation times (including the initial
time), maximum internal step, method, float32/float64 state dtype, loop choice and a complete-partition work
limit. Setup rejects oversized partitions before asking the engine to allocate
step tuples. `auto` selects an available namespace loop adapter; `unroll` uses
eager stepping; forced `scan` fails if no adapter is available. `checkpoint=True`
requires forced scan and available rematerialization. The settings, actual
engine-planned mesh and selected latent outputs each have separate reference
helpers; the constructor checks them against independently supplied numerical
provenance, along with the compiler structural identity.
The initial-state dtype must match the declared precision; no implicit cast hides
a precision change under the same numerical identity.

The initial-state callback receives dynamic named parameters and design inputs.
It returns a native real floating flat state in compiler state order. Declare
all RHS, observable-only and initial-state parameters in `parameter_names`.
Only selected named observation series are returned at requested solver nodes;
there is no temporal interpolation or added weighting/noise. The engine's
existing observation adapter retains compiled output shapes, coordinates and
physical measures.

### Opt-in fixed-stage checks

`compiled_forward_checked` accepts the same compiled model, settings and
provenance plus an `op_engine.stage_diagnostics.FixedStageCheckConfig`. It returns
`CheckedCompiledForward`; a call returns `CheckedForwardResult.outputs` and
separate native `diagnostics` with per-member stage-state, stage-RHS and accepted
endpoint finiteness flags, inclusive state-component lower-bound flags, and
strict RHS-component lower-bound flags. The
`valid` property conjoins those flags without host conversion. Diagnostics
accumulate across the entire fixed mesh, including the initial state. The
underlying solver values and derivatives are unchanged. A flagged step is
reported, not rejected; consumers decide how to handle flagged outputs before
forming a likelihood or other result. Checks cover evaluated stages and
endpoints, not the path between them or whether an observable is finite.
A finite derivative can still violate an undeclared model-specific domain
condition; callers must select the relevant RHS bounds explicitly.

Bounds use leading component indices in compiled state/RHS order. State bounds
are inclusive, while RHS bounds are strict and apply to every evaluated stage,
including a reused FSAL derivative. The initial state has no RHS evaluation;
its RHS-domain flag starts true. The static check identity includes the RHS
bounds when supplied; the prior state-only identity is preserved. An empty
bound tuple permits finite negative transformed coordinates while still checking
finiteness. The earlier five-field engine diagnostic remains supported for
state-only checks; strict RHS bounds require the six-field engine revision.
Static state maps are not supported by this checked route. The check
policy has its own `check_reference`; callers retain it alongside the existing
numerical provenance and actual engine revision. The existing
`compiled_forward` signature and named-output return remain unchanged. The
checked route loads its engine capability only when requested, so an older
`op_engine` can still run the legacy route but cannot run this opt-in route.
The published `op` extra version floor does not yet provide the checked engine
API; use a separately qualified engine revision that exports
`FixedStageCheckConfig`, `FixedStageDiagnostics` and
`CoreSolver.fixed_explicit_step_checked`.

The driver carries current state/FSAL and stores observations. Consecutive output
intervals with equal step counts share nested scans; ragged lengths start another
group. A bootstrap establishes the FSAL carry before grouped execution. See the
[bounded pipeline comparison](pipeline-performance.md) for measurements. Its inner step scan has
no stacked state-history output. Storage for results still scales with requested
outputs; reverse-mode AD can retain additional residuals. Checkpointing is an
option, not a guaranteed application memory reduction. The qualified CPU cases
cover NumPy values, JAX JIT/reused bounded `vmap`/AD, and Torch AD in float32 and
float64. CUDA/CuPy and other devices need independent qualification. Batch size
and chunking remain explicit caller choices; no unbounded batching API is added.

## Dynamic output times

`DynamicFixedForwardSettings` is an opt-in variant for units with different
observation times. Its static inputs are the number of output times
`output_count` (K) and `steps_per_interval` (n); `method`, `dtype`, `fixed_loop`,
`checkpoint` and `max_internal_steps` mean the same as above. Pass it to
`compiled_forward` or `compiled_forward_checked` with an `output_times` factory.
That factory receives `(theta, design.inputs)` and returns a native array of shape
`(K,)` in the state namespace and dtype; wrong shapes or dtypes are refused at
call time. The initial state applies at the first time. Each interval
`[t[k], t[k+1]]` takes n equal fixed substeps, starting at `t[k] + j*dt` with
`dt = (t[k+1] - t[k]) / n`. The partition is a deterministic function of the
dynamic times with a static loop length of `(K - 1) * n` steps, so one JAX trace
serves different times under `jit` and `vmap`. Each unit gets the partition its
own times define, the same as a separate per-unit call. With JAX, the scan driver
nests an outer scan over intervals and an inner scan over substeps; NumPy and Torch
step eagerly.

Outputs remain stored solver nodes at the requested times: no interpolation and
no dense output are introduced. A shared uniform mesh over a traced extent would
need interpolation to reach arbitrary output times, so it is not offered here.
Off-mesh evaluation waits for a qualified continuous extension
([OP Engine #225](https://github.com/ACCIDDA/op_engine/issues/225)).

Times must be finite and nondecreasing. A repeated time gives a zero-length
interval and an identical output, which can pad units with fewer observations
to a common K; mask padded outputs before forming a likelihood. The unchecked
route does not inspect the time values. The checked route returns
`DynamicForwardDiagnostics`: the unchanged engine stage diagnostics under `stages`,
plus a per-member `times_ordered` flag. Its `valid` property conjoins both, so
under `vmap` every unit carries its own stage and time flags. Static state maps
are refused with dynamic times.

The solver and mesh references record the rule (K, n, method and the remaining
settings), never time values, under separate reference kinds. The mesh reference
states that derivatives with respect to the times include the mesh-motion term:
autodiff differentiates the discrete map, including the dependence of every
substep size and start on the times, not only the exact trajectory's time
derivative. Tests compare values and gradients with respect to the rate, initial
state and times against closed forms and centred differences at two step counts.

### An unknown start time

Set `fitted_origin=True` when the initial state applies at an unknown time `tau`,
such as an infection time before the first measurement. Also pass an `origin`
factory, which receives `(theta, design.inputs)` and returns a native scalar in the
state dtype. The grid gains one interval, from `tau` to the first output, with the
same n substeps, so the loop has `K * n` steps. The right-hand side still receives
the time on the same axis as `output_times`.

| Output time | Returned value | Derivative with respect to `tau` |
| --- | --- | --- |
| After `tau` | Observable of the solution started at `tau` | Includes the mesh motion |
| Equal to `tau` | Observable of the initial state | Zero by choice; the one-sided derivatives differ |
| Before `tau` | Observable of the initial state, as a placeholder | Zero |

Observables are always evaluated at the requested output time. One that depends on
time explicitly, `g(t, y)`, therefore returns `g(t, y0)` before `tau`.

A value before `tau` is not a model prediction. The checked route returns the
per-output flag `after_origin` for choosing the observation model there; it does
not affect `valid`. On the unchecked route, compute the same flag as
`times >= tau`. A likelihood has a kink where `tau` crosses an observation time, and
a jump if the observation model used before `tau` does not match the initial state.
Choose n for the earliest plausible origin, where the first interval is longest.

This is the convention of OP Engine's guide to fitting an unknown start time
([OP Engine #347](https://github.com/ACCIDDA/op_engine/issues/347)). References
record the rule, not the value of `tau`, and are unchanged when the option is off.

## Static state maps

To execute compiled static maps, declare their complete ordered time tuple in
`FixedForwardSettings.impulse_times` and select `fixed_loop="unroll"`. The tuple
must match the compiled evaluators exactly and lie within the observation window.
Leaving it empty preserves the existing refusal for models declaring maps.
Scan and checkpoint execution with maps remain unsupported.

The adapter splits the fixed mesh at each declared map time. It applies an
initial-time map before the first observation, and applies subsequent maps after
integrating to their time and before observing there. All map-time outputs are
therefore post-map. Compiled simultaneous updates retain the compiler's
pre-update state semantics. The driver clears the cached final-stage derivative
after a map. Map-only parameters belong in the complete `parameter_names` layout.
Maps must preserve native state shape, namespace and dtype.

Solver and mesh references bind the map schedule and post-map observation phase;
no-event reference serialization remains unchanged. The complete split mesh uses
the same `max_internal_steps` budget. Event times are fixed construction inputs:
this interface does not differentiate event timing, locate state-triggered events
or qualify gauge-coordinate jumps. Retain the compiler and engine versions with
any result. The optional extra now requires OP System 0.11 or newer so it
retains state-map declarations:
OP System 0.10 ignores an `impulses` entry without an error, so the compiled
model runs with no events and its identity does not show the omission.

## Reproduce the complete example

The compiler floor is OP System 0.11.0, which supplies identity and impulse
metadata. The engine floor remains OP Engine 0.9.0, which supplies the ordinary
forward and sensitivity interfaces. This qualification also checks static maps:

```shell
uv sync --dev --extra study --extra op --extra jax
uv pip install 'op-system==0.11.0' 'op-engine==0.9.0'
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6'
just qualify-forward
```

[`examples/compiled_forward.py`](https://github.com/ACCIDDA/op_infer/blob/main/examples/compiled_forward.py)
constructs complete, explicitly unqualified execution metadata, returns
`6*exp(-0.7*t)` within a declared finite tolerance and prints its identities.
It is a forward-only example, with no prior, likelihood fit or posterior.
Application provenance must record its actual prior/target/design, derivative
scope, source revisions and dependencies; this example's source reference is
only the illustrative program. Qualification also exercises an actual
trade-study `Simulator.generate`/`run_grid` call and guarded checkpoint replay.
Supply complete provenance identity as the caller-managed checkpoint revision;
names or class source alone do not identify instance/model state.

## Structural identity and legacy artifacts

Provenance **schema 2** requires `structural_model: ArtifactReference`. Compiled
models reuse OP System's exact manifest digest with kind
`op-system-structural-model-v1`; unknown compiler schema kinds are refused.
Callables can reference a declared implementation/layout manifest instead.
For multiple-model studies, reference an explicit ordered model registry
containing each constituent identity, rather than labeling different models as
one compiled artifact. Model structure is separate from fitted values,
prior/design/statistical observation identity, numerical policies, estimator
stage and runtime/source versions.

`existing.with_structural_model(independently_supplied_model)` explicitly creates
a new validated schema-2 record. It does **not** relabel existing saved artifacts
or establish which model produced them. Legacy schema-1 records remain readable
only against independently expected schema-1 provenance; their serialized shape
and complete identity are preserved, and they carry no structural claim. A legacy
record does not match an expected schema-2 record. Missing model references,
unknown schema versions and meaningful mismatches fail before reuse.

The same shared record flows through forward references, simulation-bank
manifests, native NPE training checkpoints/fits/ensembles, posterior containers,
ArviZ/netCDF snapshots and calibration/selection contracts. Existing loaders and
resume guards compare the independently expected complete provenance. This adds
no second artifact identity system, authenticated publication or general shard
merger; broader merging stays with the existing provenance work.

## Compiler compatibility floor

The optional `op` extra requires op_system 0.11.0 or newer. Earlier compilers
can omit declared impulses before returning a compiled model, so an inference
adapter cannot recover or reliably detect the missing declaration. Reinstall
with `pip install --upgrade 'op-infer[op]'` (or the corresponding source
checkout extra) before compiling specifications. This raises the compiler
floor; the ordinary engine interface floor remains op_engine 0.9.0.
Checked-stage execution separately requires op_engine 0.11.0.
