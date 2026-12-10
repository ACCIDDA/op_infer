# op_infer

`op_infer` connects scientific simulators to inference libraries and calibration
checks. The initial core GitHub source release uses tag `v0.0.1`; core and
provider PyPI publication remain pending.
See the [release process](releasing.md), and start with the
[implemented capabilities and executable examples](capabilities.md); the
[architecture note](design/proposal.md) also describes planned interfaces. The
`dev` site follows reviewed public `main`. The GitHub source release deploys
its exact `0.0.1` documentation and `latest` alias independently of PyPI.

Read the [worked vignettes](worked-vignettes.md) for on-site models, figures,
interpreted results and reproduction commands.

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Connect the OP packages and fit a small model | [Stack workflow](op-stack-workflow.md) and [compiled control](compiled-inference.md) |
| Construct and assess an importance proposal | [Evidence integration](evidence-integration-workflow.md) |
| Preserve failed unit scores and independent refits | [Predictive recovery](predictive-recovery-workflow.md) |
| Reuse an actual trained conditional map | [Trained NPE companion](trained-npe-design.md) |
| Plan calibration or a replicated comparison | [Coverage planning](coverage-planning.md) and [design studies](design-studies.md) |

The navigation separates model specification, fitting, calibration, prediction,
integration and numerical qualification. Capability and API pages give the
precise boundary for each workflow.

Current workflows include [native posterior containers](posteriors.md),
[guarded numerical provenance](design/numerical-provenance.md),
[separate random streams](random-streams.md), [NumPyro NUTS](numpyro.md),
[masked-cohort sbi NPE](sbi-npe.md), [rank calibration](calibration.md),
[fixed-bank SBC execution](sbc-runner.md) and
[held-out design recovery](design-studies.md). Optional adapters have explicitly
bounded qualification. Scoped local-information and scaling reports are
implemented, while general structural identifiability, calibration certification,
general posterior geometry and automatic predictive recovery remain separate scope.
[Unit PSIS and qualified refit recovery](psis-recovery.md) are implemented as
explicitly composed, bounded workflows. Metadata does not
certify numerical accuracy.
