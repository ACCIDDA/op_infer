# From a scientific model to an inference workflow

The packages own different parts of the same workflow. Begin with the scientific
question, the measurements and the target of inference, then choose the smallest
supported interfaces needed for that task.

| Task | Owner | Executable starting point |
|---|---|---|
| Declare equations, aliases and latent observables | op_system | Its expression-model quickstart and portable-IR guide |
| Integrate the dynamics and evaluate latent outputs | op_engine | Its fixed/adaptive/replay and observation examples |
| Declare statistical priors, measurement noise and censoring | op_infer | `docs/statistical-models.md` and the sensor-calibration study |
| Fit using an established inference library | op_infer adapters | `examples/numpyro_normal.py`; the masked NPE guide |
| Assess calibration and retain failures/provenance | op_infer | `examples/normal_sbc.py` and the masked-unit SBC guide |
| Compare designs and competing outcomes | trade-study | Its serosurvey and trial-evidence examples |

## Follow one model through the numerical boundary

`examples/compiled_forward.py` declares exponential decay and a scaled latent
observable through op_system, integrates a fixed schedule through op_engine,
and returns identified outputs through op_infer. It checks values against
independent analytic decay. Run it after installing the `op` extra:

```shell
uv sync --dev --extra op
uv run --no-sync python examples/compiled_forward.py
```

The example has no observation noise, prior or fitted posterior. The statistical
model guide separately shows how one observation object controls both sampling
and log density, including its documented Normal censoring convention. Preserve
that distinction when adding a sensor model to a forward calculation.

## Check a fitting workflow with an analytic reference

`examples/normal_sbc.py` runs and resumes a fixed simulation-based calibration
bank with an exact Normal posterior. Its parameter, simulation and estimator
streams have separate addresses. The 64-replicate demonstration is deliberately
underpowered for a calibration claim; use the coverage-planning guide to discuss
replicate requirements for the chosen criterion. The native NumPyro and masked
NPE examples exercise their own library and qualification boundaries.

## Continue with implemented workflows

- [Compiled inference](compiled-inference.md) connects the model, numerical forward,
  Normal observations, native NUTS and retained SBC artifacts. It distinguishes
  the continuous analytic posterior from the discretized numerical target.
- [Hierarchical qualification](hierarchical-qualification.md) provides two bounded
  synthetic fitting controls; [hierarchical priors](hierarchical-priors.md) describes
  the portable declarations and population observables.
- [Evidence integration workflow](evidence-integration-workflow.md) and
  [raw importance integration](unit-integration.md) covers supplied nodes, local
  proposals, frozen defensive mixtures and paired precision–cost records. Support,
  normalization and proposal development remain explicit caller responsibilities.
- [Predictive recovery workflow](predictive-recovery-workflow.md),
  [unit refits](unit-refits.md) and [PSIS recovery](psis-recovery.md) retain the
  original failed attempt alongside a qualified complementary refit. They concern
  held-out prediction, not smoothing inner weights for evidence estimates.
- [Static-field refinement](static-field-qualification.md) provides a spatial
  point/integral control alongside the ODE examples.

A successful synthetic control establishes its stated boundary. Applications
still need numerical refinement, calibration and checks over their intended
model and design range. Provider campaigns additionally need an exact compatible
core/provider/framework combination; standalone core workflows need no provider.


For a concrete observation-design decision using all four packages, run the
[small analytic control](https://github.com/jcm-sci/trade-study/blob/main/examples/model_to_decision.py).
It keeps assay burden separate from compute cost and freezes the preference
before an independent evaluation bank. The [trained NPE companion](trained-npe-design.md)
separately demonstrates actual learned-map reuse with its design gate closed
until powered calibration is available.
