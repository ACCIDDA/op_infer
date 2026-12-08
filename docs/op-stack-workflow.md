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

## Extensions worth developing

- A complete small example connecting compiled dynamics, statistical observations,
  a native fitter and saved calibration artifacts, with an analytic control.
- A paired fixed/adaptive/replay sensitivity example that separates numerical
  error, simulation uncertainty and posterior approximation.
- A hierarchical or unit-integrated-likelihood example once those interfaces
  exist and pass independent qualification. Current independent priors and
  fixed-partition Normal bins do not supply that implementation.
- A cross-package environment and migration table covering released floors,
  current releases, optional dependencies and provider compatibility.

These are documentation and interface priorities. They do not promote planned
inference algorithms, unsupported observation laws or a scientific application
without its own validation.
