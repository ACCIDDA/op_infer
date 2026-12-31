# Compiled inference with an independent analytic control

The executable `examples/compiled_inference.py` joins the public compiler,
fixed-step engine adapter, declared prior and observation law, native NumPyro
NUTS and the existing SBC artifact runner. The original qualification retains
engine 0.10.0/system 0.11.0 as a historical baseline. Run that recipe in a new directory:

```shell
uv sync --dev --extra op --extra numpyro --extra study
uv pip install 'op-engine==0.10.0' 'op-system==0.11.0'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu \
uv run --no-sync python examples/compiled_inference.py compiled-control
```

For the separately checked current released pair, retain the source checkout and
replace only the explicit wheel-install step:

```shell
uv pip install 'op-engine==0.11.0' 'op-system==0.13.0'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu \
uv run --no-sync python examples/compiled_inference.py compiled-control-current
```

The earlier engine 0.10.1/system 0.12.0 control used Python 3.12,
JAX/JAXlib 0.12.1, NumPyro 0.22.0 and CPU float64. Numerical refinement passed and all eight addressed native fits
completed. The small SBC bank remains underpowered in both lanes. These receipts
do not qualify all provider/framework combinations or every available backend.
Keep the exact source commit and dependency freeze beside each separate output.
CI now runs the current engine 0.11.0/system 0.13.0 wheels as well as the
historical pair above; checked-stage qualification also uses engine 0.11.0.

The synthetic state satisfies `dx/dt = -rate*x`, with `x(0) = amplitude`.
The physical observation is `x` at five fixed times, measured independently
with Normal noise of standard deviation 0.2. The amplitude prior is Normal(0,1).
The fit holds the rate at 0.7. Negative amplitudes are allowed in this mathematical
control; it is not a nonnegative concentration model or an application analysis.

With `b_i = exp(-0.7*t_i)`, its continuous-model posterior is Normal with variance
`v = 1/(1 + sum(b_i**2)/0.2**2)` and mean
`v*sum(b_i*y_i)/0.2**2`. These closed-form moments provide an independent reference.
The numerical posterior has the same formulas with the engine's discrete basis;
the example checks their difference before reporting native sampling summaries.
That separates deterministic target error from Monte Carlo error in the fit.

## Numerical qualification and retained records

At rates 0.15, 0.7 and 2.0, the example evaluates the actual declared Normal
log likelihood and JAX first derivatives with respect to amplitude and rate.
It compares them with direct analytic exponential/Gaussian formulas at three
RK4 step bounds (0.25, 0.125 and 0.0625). Errors must not increase beyond rounding
slack; the finest likelihood and gradient errors must be below 5e-4. These are
fixture-specific absolute tolerances, not a posterior-error bound. The fitted
rate remains fixed; these checks do not qualify joint rate/amplitude inference.

`refinement.json` retains each full schema-2 provenance record, exact solver and
mesh references, observations, derivative scope, versions and source manifest.
Physical model, prior, intended target and data stay fixed across refinement;
evaluated target and execution identities change. General qualification fields
remain explicitly unqualified: this fixture does not certify arbitrary models.
Only static fixed RK4/JAX CPU float64 is exercised. Adaptive discovery, frozen
replay, other precisions/devices, Hessians, spatial integration and general
evidence calculations are outside this example's scope.

## Calibration demonstration

Eight independently addressed prior/data/fit replicates use the intended analytic
model to generate data and the numerical forward to fit it. The existing runner
retains every attempt, failure, per-fit provenance, analytic/numerical posterior
moments, sample summaries, divergences, nonfinite counts and raw diagnostic status.
Unexpected failures remain in the ledger; a failed bank exits unsuccessfully.
Existing results cannot be overwritten by rerunning this command. Native MCMC
chains are explicitly labelled correlated. Before the SBC runner admits a fit,
this scalar Gaussian fixture requires raw NumPyro ESS at least 100, classic split
R-hat at most 1.05, zero divergences/nonfinite values, mean error within six
approximate Monte Carlo standard errors of the numerical conjugate mean, and
sample variance between 0.5 and 1.5 times the numerical variance. The mean check
uses ESS capped at 128. These are declared smoke-control criteria, not a general
MCMC adequacy policy; classic R-hat is not rank-normalized R-hat and the ESS is
not bulk/tail ESS. The existing SBC runner applies its recorded ESS thinning;
this bookkeeping does not prove independence. A rejected fit stays failed.

The separate `native/` plan/result JSON and NPZ files preserve native chains and
raw diagnostics before that admission check, including nonfinite values in the
NPZ. The adapter's own adequacy status remains `not_assessed`; the fixture's
admission verdict is separate. Sampler and Monte Carlo error components record
the actual settings, without an achieved uncertainty bound.

`report.json` contains rank statistics, SD-ratio contraction, failure counts and
the existing calibration gate. Eight replicates are deliberately underpowered.
Neither an unflagged rank test nor a finite native posterior is an adequacy or
calibration verdict. Sampling variation and numerical target error remain separate.
For an actual application, expand independent references, numerical regimes,
fit diagnostics and the calibration design before making scientific claims.
