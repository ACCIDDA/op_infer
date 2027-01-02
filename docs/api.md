# API

The reference below describes the current source interfaces. Start with the
[capability and executable-example map](capabilities.md) for release status,
optional extras and qualification boundaries. A returned artifact records a
computation or declared identity; it does not by itself establish numerical
accuracy, posterior adequacy or calibration for a new application.

| Task | Public interfaces and existing worked guides |
| --- | --- |
| Identify a model, its inputs and numerical outputs | `posterior` contains immutable artifact, target and numerical provenance references and native posterior containers. `forward` supplies named latent-output protocols and callable adapters. See [forward models](forward-models.md), [posterior records](posteriors.md) and [random streams](random-streams.md). Borrowed native arrays retain their backend and graph; metadata immutability does not freeze their buffers or verify their bytes. |
| Declare priors and observation laws | `priors`, `observe` and `simulation` supply the bounded independent families and Normal censoring/interval laws in [statistical models](statistical-models.md). `hierarchy` adds [non-centred Normal/log-normal effects](hierarchical-priors.md); stationary Normal dependence has an [exact missing-gap AR1 interface](ar1-observations.md). These do not constitute an arbitrary transform or dependence catalog. |
| Fit through native libraries | Optional adapters wrap [NumPyro NUTS](numpyro.md) and [masked-cohort sbi NPE](sbi-npe.md), including their declared CPU, diagnostic and checkpoint scopes. Fitting success is separate from adequacy. |
| Construct and evaluate importance proposals | `laplace`, `mixtures`, `proposal_geometry` and `integration` provide [retained multistart construction](multistart-proposals.md), frozen defensive mixtures and [raw supplied-node/unit integration](unit-integration.md). [Development geometry](development-geometry.md) covers explicit derivative methods and incremental call histories. Construction failures and numerical refusals remain retained; neither optimization success nor a tail diagnostic certifies mode coverage or finite variance. |
| Compare precision and complete cost | `integration_study` retains planned attempts and costs for [paired integration assessments](unit-integration.md). Conditional summaries keep their actual success sets; unknown costs and failed attempts are not silently discarded. |
| Validate an estimator or report sensitivity | `calibrate`, `sbc`, `masked_sbc`, `gates`, `readings`, `reporting` and optional adapters supply [fixed-bank calibration](calibration.md), [gate records](gates.md), [directional/learning reports](calibration-reporting.md) and [data-dependent calibration and power sensitivity](data-sensitivity.md). Qualify the complete application and its prespecified rule separately. |
| Compare unit predictions or designs | `loo` supports [complete-complement refits](unit-refits.md); `adapters.psis` supplies [native PSIS with explicit qualified recovery](psis-recovery.md). `compare` and `design` retain aligned unit-score contrasts and [design-study outcomes](design-studies.md). Failed PSIS results remain diagnostic-only. Refit recovery preserves the original attempt and requires a matching independent qualification. |

The `study` extra delegates execution and resampling to trade-study. Native
samplers, optimizers, diagnostics and scoring rules remain owned by their
respective libraries. The [capability map](capabilities.md) distinguishes the
available bounded interfaces from reserved extensions and links the actual
executable controls.

## Package version

<span id="op_infer.__version__"></span>

`op_infer.__version__` is the installed distribution version string. It does
not assert publication status or qualification of an optional extra. The
package doctest and installed-wheel checks execute this import.

::: op_infer.geometry

::: op_infer.params

::: op_infer.priors

::: op_infer.hierarchy

::: op_infer.observe

::: op_infer.forward

::: op_infer.adapters.op

::: op_infer.likelihood

::: op_infer.integration_study

::: op_infer.mixtures

::: op_infer.laplace

::: op_infer.proposal_geometry

::: op_infer.integration

::: op_infer.estimators

::: op_infer.posterior

::: op_infer.adapters.arviz

::: op_infer.adapters.posterior_store

::: op_infer.adapters.rng

::: op_infer.adapters.numpyro

::: op_infer.adapters.compilation

::: op_infer.adapters.numpyro_store

::: op_infer.adapters.resumable_store

::: op_infer.adapters.numpyro_resumable

::: op_infer.calibrate

::: op_infer.coverage

::: op_infer.adapters.tarp

::: op_infer.compare

::: op_infer.audit

::: op_infer.ensemble_calibration

::: op_infer.identify

::: op_infer.adapters.op_identify

::: op_infer.adapters.structural_identifiability

::: op_infer.design

::: op_infer.rng

::: op_infer.registry


## SBC execution

::: op_infer.sbc

::: op_infer.masked_sbc

::: op_infer.stress

## Native masked NPE

::: op_infer.adapters.sbi

## Saved gate records

::: op_infer.gates

::: op_infer.readings

## Shared statistical models

::: op_infer.simulation

::: op_infer.cohort

## Unit refits

::: op_infer.loo

::: op_infer.adapters.psis

::: op_infer.adapters.sensitivity

## Learning and directional reporting

::: op_infer.reporting

## Shared reporting defaults

<span id="op_infer.calibrate.MAX_FAILED_FRACTION"></span>
<span id="op_infer.calibrate.POWER_FLOOR"></span>
<span id="op_infer.ensemble_calibration.LEVELS"></span>

The legacy calibration defaults are `MAX_FAILED_FRACTION=0.10` (fraction of
planned replicates) and `POWER_FLOOR=200` (replicate count). Neither establishes
power or a universally appropriate failure budget. Declare the application rule
and qualification separately. `ensemble_calibration.LEVELS=(0.5, 0.9)` gives the
nominal central coverage probabilities used by its descriptive member panels.

```python
from op_infer import __version__
from op_infer.calibrate import MAX_FAILED_FRACTION, POWER_FLOOR
from op_infer.ensemble_calibration import LEVELS

assert isinstance(__version__, str) and __version__
assert MAX_FAILED_FRACTION == 0.10
assert POWER_FLOOR == 200
assert LEVELS == (0.5, 0.9)
```
