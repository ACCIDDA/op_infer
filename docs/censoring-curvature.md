# Normal censoring scores and curvature

The existing `log_prob` functions retain native JAX and Torch derivatives with
respect to the latent input. Use native automatic differentiation of this scalar
log probability for the score and negative Hessian. No finite difference,
independent residual model or private optimizer is introduced.

Let the measurement mean be `mu = offset + slope * latent`, with fixed positive
standard deviation `sigma`. For a reported interval, denote the conditional mean
and variance of the standardized Normal variable by `m` and `v`. Differentiating
the interval probability gives the latent score `slope * m / sigma` and negative
second derivative `slope**2 * (1 - v) / sigma**2`. These are the diagonal
observation contributions for independent cells. For a left-censored reading at
standardized endpoint `b`, `m = -phi(b)/Phi(b)`; the right-tail expression uses
the survival function. These inverse-Mills expressions describe the derivative;
the implementation differentiates native stable log-CDF kernels instead of
forming unstable tail ratios. Exact interior readings retain the usual Normal
density score and curvature.

For a nonlinear latent prediction `g(parameter)`, the generalized Gauss–Newton
contribution is `J.T @ diag(curvature) @ J`. The exact parameter Hessian also
contains the prediction's second derivatives weighted by the observation score.
The two objects coincide only when those additional terms vanish. Standard
deviation, cutpoints, affine coefficients and masks are fixed for this contract;
learnable noise or reporting thresholds require their own derivative validation.

`just qualify-statistics` compares JAX JIT and Torch gradients and Hessians with
independent truncated-Normal moments. Finite intervals use centered quadrature,
which avoids subtracting nearly equal second moments in the narrow-interval
reference. Infinite-tail references use
[SciPy's standardized truncated Normal](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.truncnorm.html).
The fixed float64 controls include twelve-standard-deviation tails, a
0.001-standard-deviation interval near ten standard deviations, an interval
crossing a negligible tail, negative affine slope, clipped readings, exact
readings and masked missing NaNs. These bounded controls do not establish uniform
accuracy for arbitrary tails, unresolved intervals, reduced precision or learned
reporting rules. Do not silently floor curvature or replace a nonfinite result.

The same qualification compares every actual native sampled observation with an
independent SciPy density or mass function for all seven IID families, on JAX
and Torch in float32 and float64. NumPy laws use those native SciPy kernels.
Normal AR(1) has a separate stationary missing-gap marginal contract. Correlated
count laws and non-Normal censoring require explicit probability models before
implementation; a generic AR(1) label does not determine those distributions.
