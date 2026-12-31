# Restricted reference and native synthetic smoke

This follow-up to the [deterministic ODE controls](synthetic-ode-controls.md)
addresses issue #147. It composes existing OP compiler/engine, cohort, NumPyro,
sbi and snapshot interfaces. Its fixed plan is
`examples/synthetic_smoke_plan.json`; no stage runs on import, spawns workers or
retries a failed attempt. These are finite software and inference wiring
controls, with no application accuracy or calibration claim.

## Targets and precision

The observed dataset is generated once at deterministic-plan point zero using
DOPRI5 with 64 substeps and nonlinear coefficient 0.75. The generator reads fixed
times and masks, generates independent Normal readings, then applies the known
reporting limits to produce fresh censor statuses. Existing observed readings
and statuses never enter generation of the NPE bank. Each of its 512 total rows
has independent full-prior individual effects and separately addressed parameter
and simulation randomness. There are no replacement rows after failure.

The restricted reference varies only `rate_location` and `origin_latent`, fixing
log scale at `log(0.15)` and individual effects at `(0.2,-0.7,0.5,1.1)`. Its
density contains exactly the two varying Normal prior factors. Independent
bisection of the monotone log-root equation supplies the likelihood, without
reusing numerical integration stages. Eight Simpson grids cross 8/10 prior SD
domains with 65/129/257/513 points per axis, evaluated in batches of 16 rows.
All grids are retained. The 257/513 log-evidence, mean and SD differences and
finest cross-domain moment differences must be at most `1e-4`. The tail report
combines a prior-tail bound with a quadrature evidence estimate; it is explicitly
an uncertified posterior-tail estimate. This slice does not certify the full
hierarchy's marginal posterior.

Four fixed parameter points compare the actual two-site NumPyro density to
both the bisection grid kernel and a separate scalar-root likelihood, with
analytic prior/likelihood gradients. Finite density differences must be at most
`1e-4` and scaled gradient differences at most `2e-4`. No restricted NUTS fit is
added to these controls.

The one full NUTS attempt targets all seven original latent Normal sites, with
two sequential chains, 256 warmup and 256 retained transitions per chain,
identical declared truth starts, target acceptance 0.9 and depth six. It uses
CPU float64. All seven quantities are reported when available; the prospective
selected gate requires finite retained values, no retained divergences and
rank R-hat at most 1.05, bulk ESS at least 100 and tail ESS at least 100 for the
three population coordinates. Identical starts limit multimodal detection.
Uncollected warmup diagnostics are unavailable.

The one NPE attempt targets only those three population coordinates, marginalizing
independently generated individual effects. The existing permutation-invariant
set embedding receives values, times, masks, statuses and reporting limits.
It cannot identify named individual effects. The generator and saved raw bank
use float64; the fixed plan explicitly chooses float32 native parameters,
features, conditioning and posterior draws. Both original and converted bank
arrays are retained, with the actual training/validation row IDs. The native
budget uses `max_epochs=19` and verifies at most 20 cumulative completed epochs.
The single conditioned result has 256 draws on a **seed** axis, distinct from
NUTS chains. Derived sigma/origin summaries use recorded float64 transformations.

## Fail-stop numerical checks

The checked model requires finite stages, state, domain/time/origin conditions,
strictly positive `x`, finite readouts, finite latent coordinates and finite
prior/likelihood/joint densities. An ordered stopped-metadata callback sits
outside the pure inner-unit vmap. A failed condition durably records the first
flags and raises. It does not clip states, floor logarithms, return minus
infinity, replace bank rows or silently truncate the prior. This observes the
primal checked boundary; it does not certify every backward primitive.

Twelve fresh-process controls check four-point eager/JIT guarded-versus-plain
finite raw-byte equality, independent joint density/gradients, pure seven-key
postprocessing, actual native initialization, unretained/retained native
collection plumbing, a valid-start native velocity-Verlet update, intended
one-unit/readout/likelihood/time faults, delayed effects and refusal of ordered
callback outer vmap. They perform no MCMC or adaptation and do not claim
qualification of sampler warmup/sample phases. Both original and secondary
synchronization failures are retained before an attempt can report success.

## Commands and resource ownership

Install the `op`, `numpyro`, `arviz` and `diagnostics` extras. The fixed numerical
runtime is JAX/JAXlib 0.12.2, NumPyro 0.23.0, engine 0.11.0 and system 0.13.0,
with CPU float64 enabled before starting the process. The NUTS diagnostic gate
uses ArviZ Stats 1.3.3 and Base 1.3.1. NPE additionally requires sbi 0.28.0 and
Torch 2.16.0+cpu, actual native inference/neural-net/tracking imports and the
checkpoint/snapshot dependencies before any bank generation.

Run `examples/qualify_synthetic_smoke.py CASE NEW_DIRECTORY` once for each of the
twelve names printed by `--help`, sequentially with a frozen source/environment.
Budget each process at four CPUs, 6 GiB and 20 minutes; a caller may impose a
tighter aggregate scheduling deadline. Keep every attempted, missing or failed
case. Then run `examples/run_synthetic_smoke.py observed-and-reference NEW_DIRECTORY`
in a fresh four-CPU, 6 GiB, 20-minute worker. Independently audit its observed
NPZ/checksum, all eight grids and four native points before fitting.

The `nuts` and `npe` stages each require a fresh output directory plus
`--dataset OBSERVED_NPZ --expected-dataset-sha256 INDEPENDENTLY_VERIFIED_SHA256`.
Budget NUTS at four CPUs, 8 GiB and 45 minutes; budget NPE at four CPUs, 8 GiB and
30 minutes, at most one active fit worker. The caller owns resource enforcement,
source/runtime/input availability, stage ordering and a worker-lifetime lease.
The CLI does not provide an HPC executor or automatic recovery. A failed NUTS
attempt does not authorize a retry; NPE can proceed on the same verified dataset
after its own preflight, with comparison unavailable.

Numeric observations, raw bank rows and grids use compressed NPZ. Bank rows
reference one shared fixed-design payload. Posteriors use `write_netcdf` and
`load_netcdf` with exact-value verification and no silent overwrite. The NPE
model and training checkpoint use the existing native save/load helpers.
Keep source archives, plan, exact dependencies, commands, resource records,
keys, warnings, failures and all raw numeric evidence. A summary file is not a
replacement for those artifacts.

## Recorded finite outcome

The fixed local reference stage passed all eight-grid/four-point controls and
independent raw checks. The one NUTS attempt failed a checked proposal during
native collection. Unit `u3` failed stage/accepted lower-bound, strict-positive
readout and finite-readout checks; the likelihood/joint-density flags were also
false. The coordinates and prior density remained finite. Native phase and
transition index were unavailable. No posterior or adequacy result was
published, and the attempt was not retried.

The separate NPE attempt completed its 512-row bank, 20 epochs and 256 conditioned
draws. Native warnings about constant design/context feature dimensions and
reaching the epoch cap before the network fully converged are retained. Its
adequacy remains unassessed: this small bank and finite output
cannot establish accuracy or calibration. The NUTS–NPE posterior comparison is
unavailable. The prescribed eight held-out SBC IDs and bounded projections require
a separate plan and command; neither is implied by this smoke result.
