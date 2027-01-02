# Scoped structural and local information reports

`op_infer.identify` separates existing compiler scaling evidence from local
Gaussian information at one design and parameter point. Neither a small
eigenvalue nor a reported scaling count supplies an identifiable parameter
dimension or a model-selection penalty.

## Compiler reports

`adapters.op_identify.scaling_assessment(compiled)` copies the compiler's existing
action basis, parameter-base order, invariant monomials and probe record. It
performs no second gauge detection. The source is the compiler's schema-1
structural identity; an independently expected identity can be required.

Unassessed and unsupported reports have no ranks. A supported analysis returning
zero generators has `status="reported"` and rank zero, with its restricted
scaling scope retained. Operator/history/table and gauge-fixed execution require
separate contracts and return unsupported. Parameter-base actions are distinct
from expanded physical parameter sensitivity coordinates.

Finite probes retain seed, scales, observables and tolerances; the producer's
structural homogeneity flag is separate. Initial conditions and prior effects
remain unassessed by this record. No coordinate map, prior pushforward or anchor
is applied. General transformations must preserve support, induced priors and
Jacobians in their separately qualified parameterization interface.

## What perfect observations would determine

`adapters.structural_identifiability.local_identifiability(compiled)` asks which
parameters, initial states and derived quantities an observation scheme would determine
with noise-free values at all times. A parameter without such an answer cannot be learned
from any amount of data; one with an answer can still be hard to learn from real data.

```python
from op_infer.adapters.structural_identifiability import local_identifiability
from op_system import compile_spec

model = compile_spec(
    {
        "kind": "expr",
        "state": ["T", "I", "V"],  # target cells, infected cells, virus
        "equations": {
            "T": "-beta * T * V",
            "I": "beta * T * V - delta * I",
            "V": "production * I - clearance * V",
        },
        "observables": {
            "viral_load": {"expr": "V"},
            "R": {"expr": "beta * T * production / (clearance * delta)"},
        },
    }
)
report = local_identifiability(model, quantities=["R"])
print(dict(report.parameters))
print(report.quantities, report.rank, report.unknowns)

known = local_identifiability(model, quantities=["R"], known_initial_states=["T"])
print(known.rank, known.unknowns)
```

Output:

```text
{'beta': 'local', 'clearance': 'local', 'delta': 'local', 'production': 'none'}
(('R', 'local'),) 6 7
6 6
```

The viral load does not determine the production rate, because only its product with the
number of target cells matters. The reproduction number is still determined. With a known
initial number of target cells, all unknowns are.

- **Derived quantities** are observables of the model that you name in `quantities`. They
  are not measured. States and quantities are assessed at the initial time.
- **Observation schemes** are compared by naming different `observables`, or by including
  an unknown scale or offset of an assay in their expressions.
- **Every initial value is an unknown of its own**, also if the model declares a number or
  an expression for it. Name the states whose initial values are known.
- **Known initial states** are taken as generic values. A known zero can give less
  information than reported.
- **Equations must be rational.** Give Hill exponents as numbers. Models with other
  functions, scheduled impulses, or more than 128 states get the
  status `"unsupported"` with a reason, which is no statement about identifiability.

The test expands the outputs as power series at a random point, modulo a prime, and counts
independent derivatives ([Sedoglavic 2002](https://doi.org/10.1006/jsco.2002.0532)). It
has no tolerance and needs no Julia. `"local"` means that finitely many values are
possible.

### Are the values unique?

`global_identifiability` also asks whether only one value is possible, and which functions
of the parameters are determined. In the example, `delta` and `clearance` can be exchanged:
only their sum and product are unique.

It uses [StructuralIdentifiability.jl](https://docs.sciml.ai/StructuralIdentifiability/stable/)
in a Julia project that contains the package:

```shell
julia --project=identifiability -e 'using Pkg; Pkg.add("StructuralIdentifiability")'
```

```python notest
from op_infer.adapters.structural_identifiability import global_identifiability

report = global_identifiability(
    model,
    quantities=["R"],
    julia=["julia", "--project=identifiability"],
    timeout=900,  # seconds
    memory=4,  # gigabytes
)
```

Its elimination can use all memory and run for days, also for
[small models](https://github.com/SciML/StructuralIdentifiability.jl/issues/419) with
nonlinear denominators. A longer run or more memory often does not help. The function
therefore computes the local answer first. It ends Julia at the time or memory limit and
keeps the local answer. `global_status` is then `"timeout"` or `"memory"`, or `"failed"`
if the computation ended with an error. The affected
statuses stay `"local"`. That is no evidence against uniqueness.

Before you raise the limits:

1. Stop if the local answer suffices. A quantity with `"none"` cannot be unique.
2. Remove scaling symmetries. `scaling_assessment` finds them. Write the model in ratios,
   so that no direction is undetermined (`rank == unknowns`).
3. Remove states by conservation laws. If `S + I + R` is constant, replace one state by a
   parameter. The elimination is often faster with
   [fewer states](https://github.com/SciML/StructuralIdentifiability.jl/issues/63).
4. Use small integer exponents and measure more states, which shortens the elimination.
   First decide the uniqueness of a submodel whose outputs are measured.

Every new Julia process compiles for some minutes, independent of the model. op_infer uses
one worker thread, because parallel bases need more memory. For many models, a
[system image](https://julialang.github.io/PackageCompiler.jl/stable/) avoids the
compilation; pass it in the command, as in `["julia", "--sysimage=identifiability.so"]`.

## Native finite-design Gaussian information

For derivatives J of the actual measurement mean and known fixed independent
standard deviations, `gaussian_mean_information` returns `J.T @ diag(1/sigma**2)
@ J`. All leading cells represent independent measurements. The result is a
data-only sum, with no prior curvature or nuisance elimination.

```python
import numpy as np
from op_infer.identify import (
    InformationContext,
    gaussian_mean_information,
    local_spectrum,
)
from op_infer.posterior import ArtifactReference


def ref(name):
    return ArtifactReference.from_bytes(name.encode(), kind="toy-v1")


context = InformationContext(
    source_model=ref("linear-mean"),
    design=ref("two-independent-measurements"),
    parameter_point=ref("a,b=0,0"),
    initialization=ref("no-ODE-initial-state"),
    observation=ref("known-sigma=2"),
    numerical=ref("analytic-mean-derivative"),
    qualification=ref("independent-linear-reference"),
    parameter_names=("a", "b"),
    parameter_units=("unitless", "unitless"),
    observable_names=("a+b", "a-b"),
)
information = gaussian_mean_information(
    np.array([[1.0, 1.0], [1.0, -1.0]]),
    np.array(2.0),
    context=context,
)
assert np.allclose(information.matrix, np.eye(2) / 2)
report = local_spectrum(information, rtol=1e-8, atol=1e-12)
assert report.local_rank == 2
# Content references bind these complete typed reports, not a global proof.
assert context.reference.kind == "op-infer-InformationContext-v1"
assert report.reference.kind == "op-infer-LocalSpectrum-v1"
print(information.matrix.tolist())
print(report.local_rank, int(information.n_observed))
```

Output:

```text
[[0.5, 0.0], [0.0, 0.5]]
2 2
```

Sensitivity shape is `(..., observables, parameters)`. Sigma is native scalar or
has the full measurement shape; an optional native boolean mask has that exact
shape. Missing NaNs are replaced before arithmetic. Invalid selected values,
nonpositive noise or no observed cells return native `valid=False` and a NaN
matrix. They cannot receive a spectrum or an invented rank-zero result.

The default `InformationLimits` bound is 128 parameters and 16,777,216 sensitivity
elements. Computation retains a weighted sensitivity temporary and a dense
parameter matrix, with no observation-by-observation covariance matrix. Borrowed
input storage, native AD graphs, compiler memory and whole-process RSS are not
bounded by those limits. NumPy/JAX/CPU Torch float32/64 and JAX JIT/Torch native
gradients are qualified; additional devices require separate evidence.

The native matrix remains available for AD/JIT. `local_spectrum` is an explicit
host snapshot/reporting boundary, preserving units, context, actual eigenvalues
and caller-declared absolute/relative rank tolerances. Its rank is local and
coordinate-dependent. For example, the globally injective mean `theta**3` has
zero local information at zero; that alone establishes no global symmetry.

## Consume engine measured sensitivities

`information_from_sensitivities(solution, observation, context=context)` accepts
the reviewed engine `SensitivitySolution` and an uncensored iid Normal law. The
source model, numerical execution, ordered parameter/output layouts and exact
observation-law identity must match the expected context. Known affine sensor
slopes multiply the measured sensitivities; fixed offsets have zero derivative.
The law's fixed scale supplies variance.

The engine already includes initial-condition and direct measurement-parameter
terms through `dg/dy @ S + dg/dtheta`. Keep an independent initialization-function
reference and parameter-point reference in the context. Native arrays remain
borrowed; those references are caller-supplied content claims, not automatic
hashes or authentication of numerical inputs. Numerical qualification inherits
the solver mesh and derivative producer. `sensitivity_execution_reference`
records relevant settings, actual mesh, dtype and layouts without copying arrays.

Count/censored/correlated observations, parameter-dependent variances, nuisance
profiling, general transformed coordinates, observed posterior curvature and
separate structural tools retain their separate scopes. An RHS state
Jacobian is not a measured-mean parameter sensitivity or a Fisher matrix.

## Qualification

`just qualify-identify` requires actual compiler derivatives, engine forward
sensitivities, JAX and Torch. The lowest-dependency CI lane installs the exact
released interface floors, `op-system==0.11.0` and `op-engine==0.9.0`.
The independent references cover unequal noise, masked NaNs, native dtype and
gradients, matrix/rank guards, source/layout mismatches and a measured ODE
response with both initial-only and measurement-only parameters. A nonlinear
counterexample checks that a local rank result never creates a structural claim.
Current/minimum statistical CI also executes the native algebra tests.
