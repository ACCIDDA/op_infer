# op_infer

`op_infer` connects scientific simulators to inference libraries and calibration
checks. Initial core and provider 0.0.1 releases are prepared but unpublished.
See the [release process](releasing.md), and start with the
[implemented capabilities and executable examples](capabilities.md); the
[architecture note](design/proposal.md) also describes planned interfaces. The
`dev` site follows reviewed public `main`. Numeric release documentation will
be created with the first published release; no stable `latest` tree is yet
available.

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
