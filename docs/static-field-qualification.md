# Static physical-field refinement control

`examples/static_field_refinement.py` uses released OP System and OP Engine
interfaces to evaluate one continuous density field on three fixed nonuniform
meshes. Its physical definition is
`rho(x,t) = amplitude * (1+x**2) * exp(-rate*t)` on `[0,1]`. The Normal amplitude
prior has the same meaning on every mesh; mesh nodes do not acquire independent
priors. Rate is a supplied control, differentiated for the numerical comparison;
this example performs no posterior fit.

The two observations are the physical integral with respect to `dx` and the
field value at the shared physical coordinate `x=0.25`, at times `0, 0.5, 1`.
The synthetic data and Normal measurement law remain fixed. Declared nonuniform
trapezoid measures approximate the integral; the compiler/engine observation
interface owns aggregation and coordinate selection. Both meshes and time steps
are refined. The analytic reference uses the continuous integral `4/3` and the
exact exponential solution, rather than another mesh solve.

Run with the `op`, `numpyro`, `jax` and development dependencies, using OP System
0.11.0 or newer and OP Engine 0.10.0 or newer:

```sh
just qualify-static-field
uv run --no-sync python examples/static_field_refinement.py NEW_DIRECTORY
```

The plan is written before execution. Each level retains observations, parameters,
fixed data, likelihood, first derivatives and their analytic references, plus
source-bound provenance. A fixed successive-error ratio of 0.3 checks both
likelihood and maximum gradient error. The example reports achieved reference
errors; solver settings and quadrature controls are not error bounds. Separate
time, spatial quadrature and unused uncertainty components remain explicit.

Across refinements the physical prior, basis interpretation, design and intended
likelihood identity stay fixed. Mesh, topology, compiler structure, evaluated
observation weights and evaluated likelihood identities change. The existing
provenance loader refuses a coarse artifact under the fine expected execution.
Unit controls independently check the analytic score by differentiation of the
Gaussian equation and compare compiled output with explicit discrete quadrature.

This qualifies a bounded frozen-field synthetic case. There is no spatial PDE,
adaptive remeshing, transfer between mesh epochs or production scientific fit.
`NumericalExecution` can record `learnable_fixed_topology` metadata, but that field
alone does not establish a differentiated geometry implementation or its
qualification. Learnable coordinates, mesh-selection derivatives, adaptive
replay and topology changes need separate executable contracts and evidence.
