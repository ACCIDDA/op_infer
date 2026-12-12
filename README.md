# op_infer

`op_infer` provides inference interfaces and checks for scientific simulators. It works with
[`op_system`](https://github.com/ACCIDDA/op_system) (model specification),
[`op_engine`](https://github.com/ACCIDDA/op_engine) (simulation engines) and
[`trade-study`](https://github.com/jcm-sci/trade-study) (experiment orchestration).
The package is pre-alpha. Core and provider release metadata is `0.0.2`.
The earlier `v0.0.1` was a core GitHub source release, independently of PyPI.
After publication, install the exact core with `pip install "op-infer==0.0.2"`;
for source installation use
`pip install "op-infer @ git+https://github.com/ACCIDDA/op_infer.git@v0.0.2"`
once that tag exists. Check distribution availability and the exact release
before installing. A GitHub release alone does not establish PyPI publication
or Zenodo ingestion. The [release guide](https://accidda.github.io/op_infer/dev/releasing/) records verification.

[![CI](https://github.com/ACCIDDA/op_infer/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/ACCIDDA/op_infer/actions/workflows/ci.yaml)
[![Docs](https://github.com/ACCIDDA/op_infer/actions/workflows/docs-pages.yml/badge.svg?branch=main)](https://accidda.github.io/op_infer/dev/)
[![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange)](https://accidda.github.io/op_infer/dev/capabilities/)
[![Python 3.12–3.14](https://img.shields.io/badge/python-3.12%E2%80%933.14-blue)](https://github.com/ACCIDDA/op_infer/blob/main/pyproject.toml)
[![Core: MIT](https://img.shields.io/badge/core-MIT-blue)](https://github.com/ACCIDDA/op_infer/blob/main/LICENSE)

## Start with a workflow

| Task | Guide |
| --- | --- |
| Connect model, solver, likelihood and checks | [OP stack workflow](https://accidda.github.io/op_infer/dev/op-stack-workflow/) and [compiled inference control](https://accidda.github.io/op_infer/dev/compiled-inference/) |
| Construct, freeze and assess an importance proposal | [Evidence integration](https://accidda.github.io/op_infer/dev/evidence-integration-workflow/) and [development geometry vignette](https://accidda.github.io/op_infer/dev/development-geometry/) |
| Retain failed predictive scores and qualify independent refits | [Predictive recovery](https://accidda.github.io/op_infer/dev/predictive-recovery-workflow/) |
| Fit a native posterior or reuse a trained map | [NumPyro NUTS](https://accidda.github.io/op_infer/dev/numpyro/), [masked NPE](https://accidda.github.io/op_infer/dev/sbi-npe/) and [trained reuse](https://accidda.github.io/op_infer/dev/trained-npe-design/) |
| Plan calibration and replicated design evaluation | [Coverage planning](https://accidda.github.io/op_infer/dev/coverage-planning/), [SBC](https://accidda.github.io/op_infer/dev/sbc-runner/) and [design studies](https://accidda.github.io/op_infer/dev/design-studies/) |

The [development documentation](https://accidda.github.io/op_infer/dev/) follows
public `main`, with task navigation, executable examples and API reference.
Each core release deploys its exact numeric documentation and updates `latest`
for a final version; these do not imply PyPI publication. Record the source
commit as well as the package version.

## Implemented interfaces and limits

- Immutable provenance and likelihood-target references, native posterior
  containers, identified callable/compiled forwards and addressed random streams.
- Five independent prior families, bounded non-centred Normal/log-normal
  hierarchies, seven iid observation families, scoped Normal censoring and
  stationary fixed-correlation Normal AR1 observations with gap handling.
- Optional native NumPyro NUTS and sbi 0.27/0.28 masked-cohort NPE, borrowed banks,
  exact-runtime checkpoints and guarded snapshots.
- Supplied-node raw importance evaluation with persisted banks, bounded native
  [multistart/local Laplace construction](https://accidda.github.io/op_infer/dev/multistart-proposals/),
  frozen defensive mixtures and paired precision–cost records.
- Complete unit-complement refits, native PSIS and explicitly qualified recovery
  that retains failed attempts and conditioning identities.
- Failure-aware rank/data-quantity SBC, PIT, coverage/TARP, ensemble diagnostics,
  power sensitivity and provenance-bound calibration/design reading policies.
- A separate [GPL flepimop2 process provider](https://github.com/ACCIDDA/op_infer/blob/main/flepimop2-op_infer/README.md).

These are bounded interfaces and manufactured qualification controls. General
correlated hierarchies, arbitrary observation laws or transforms, global mode
discovery, automatic application-calibration certification, general
identifiability and EVSI remain outside the implemented scope. Reserved extras
for other inference libraries do not imply implemented adapters. Samplers remain
in their native libraries. Use the [capability index](https://accidda.github.io/op_infer/dev/capabilities/) to
check the precise support and evidence for an interface.

## Motivation

The package draws on repeated implementation work and reported failures in several modeling projects:
- priors maintained twice, once per backend;
- simulator and likelihood noise models drifting apart;
- point masses mis-ranked in SBC;
- coverage checks at too few replicates;
- test cohorts outside the training distribution;
- mixed-provenance simulation shards;
- importance samplers with effectively infinite variance;
- −∞ units swamping comparisons.

It aims to reduce that duplication. Its implemented statistical-model surface
is deliberately bounded; the capability guide identifies remaining interfaces.

## Development principles

These guide implementation. They include planned work as well as existing
interfaces; consult the capability guide for current support.

1. Array-API polymorphism for the data model (parameters, transforms, priors, observation models, per-unit
   integrals); backend-native samplers behind adapters.
2. A new module needs implementations in at least two projects or an active consumer issue.
3. One observation object per data stream, used by simulation and likelihood alike.
4. Provenance on every artefact; loaders refuse mismatches.
5. Specify gate criteria before examining results and record later amendments.
6. Failures are counted, never dropped.
7. Explicit, independent random streams.

## Layout

| Path | Contents |
|---|---|
| `src/op_infer/` | MIT core: provenance/posteriors, `forward`, `rng`, bounded `priors` and `observe` catalogs, `calibrate`, `sbc`, `compare`, `design`, optional `adapters`; unimplemented reserved surfaces remain design placeholders |
| `flepimop2-op_infer/` | GPL-3.0-or-later flepimop2 provider (process and parameter modules), as for `flepimop2-op_system` and `flepimop2-op_engine` |
| `docs/design/proposal.md` | Package architecture and planned interfaces |

## Install (development)

```bash
uv sync --dev            # core
uv sync --dev --extra study --extra diagnostics  # orchestration and diagnostics
just ci                  # format check, lint, mypy, tests, docs
```

Optional extras: `jax`, `torch`, `numpyro`, `blackjax`, `sbi`, `pyabc`, `diagnostics`, `tarp`, `arviz`, `study`
(trade-study), `op` (op_system + op_engine), `julia`, `pypesto`.

For the tested CPU NPE installation, use the explicit optional Torch recipe in
[the trained-map guide](https://accidda.github.io/op_infer/dev/trained-npe-design/); core users need no native
sampler or accelerator dependency. Core and provider must use matching source
revisions until their separate releases are published.
Report suspected vulnerabilities through the
[security policy](https://github.com/ACCIDDA/op_infer/blob/main/SECURITY.md).

## Licence

Core: MIT. Provider (`flepimop2-op_infer`): GPL-3.0-or-later, because it imports flepimop2.

Read the [worked vignettes](https://accidda.github.io/op_infer/dev/worked-vignettes/)
for on-site inputs, interpreted results and reproducible controls.
