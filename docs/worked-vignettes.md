# Worked vignettes

Start with a small problem whose reference answer is known. These pages show
the model, executed outputs, figures, interpretation and reproduction commands
on the documentation site.

| Question | Worked page | Result to inspect |
| --- | --- | --- |
| What does an SBC ledger establish? | [Exact Normal posterior and SBC](normal-sbc-vignette.md) | Analytic posterior, all 64 ranks, resume counts and an underpowered outcome |
| How can local mode construction miss mass? | [Multistart proposals](multistart-proposals.md) | Whole-mixture densities and every fresh integral estimate, including missed-mode controls |
| What does development-only fitting improve? | [Mixture geometry fitting](development-geometry.md) | Original-law objectives, fresh evaluation banks and heavy-tail failures |
| How do compiled equations become calibrated posteriors? | [Within-host model](within-host-workflow.md) | Batched solves, a censored log-scale readout, a hierarchy, NUTS and NPE on one cohort, and SBC on both |
| How does a numerical forward enter a native fit? | [Compiled inference](compiled-inference.md) | Closed-form posterior moments, numerical refinement and bounded native fitting |
| What survives predictive failure and recovery? | [PSIS and independent refits](psis-recovery.md) | Failed diagnostics, complete host-complement conditioning and retained recovery history |
| When may a trained map be reused? | [Trained NPE design reuse](trained-npe-design.md) | Training-bank independence, design/size scope and total preparation/evaluation costs |

The proposal pages illustrate construction and evaluation as separate stages.
Their finite-bank diagnostics cannot certify support coverage or a finite
importance-sampling variance. The SBC page illustrates bookkeeping and an
independent posterior reference; its small bank cannot establish calibration.
Use the [capability map](capabilities.md) and each page's stated qualification
scope before adapting a workflow to another model.
