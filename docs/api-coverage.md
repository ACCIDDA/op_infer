# Public API and executable workflow inventory

The [API reference](api.md) describes development source. Use the version
selector for a released version; a declaration in this inventory does not make
an unreleased interface available in an older wheel. The initial publication
remains separate from development documentation.

The checked source inventory in
[`scripts/api_inventory.json`](https://github.com/ACCIDDA/op_infer/blob/main/scripts/api_inventory.json)
maps each supported core import to its canonical definition, record layout,
library-owned methods, rendered reference, workflow and existing executable
controls. It includes reexports and methods inherited within `op_infer`.
Imported implementation dependencies, generated Python/Pydantic helpers,
upstream-library methods and private lifecycle hooks are excluded. Pydantic
`model_config` is class configuration rather than a statistical parameter.
`__call__` remains a documented callable contract. Empty reserved modules have
no public exports and supply no implementation merely by existing.

| Task | Actual source and independently checked result |
| --- | --- |
| Evaluate local Gaussian information | [Information guide](identifiability.md): the actual Python block runs in `tests/test_api_inventory.py`. Its weighted linear design gives `0.5 * I`, local rank two and two observed cells. `tests/test_identify.py` separately checks unequal noise, masks, invalid selections and native gradients. |
| Bind input/output/provenance identities | [Forward guide](forward-models.md), [posterior guide](posteriors.md); `tests/test_forward.py` and `tests/test_posterior.py`, including mismatched identities and native layouts. |
| Construct and evaluate proposals | [Multistart](multistart-proposals.md) and [unit integration](unit-integration.md); existing Laplace, supplied-node, mixture and paired precision/cost tests retain failures and planned attempts. |
| Retain complete importance/cost records | [Unit integration](unit-integration.md) links the actual supplied-node and precision/cost source examples. Existing tests check analytic integral formulas, planned/failure counts, side-specific successful sets, paired differences, unknown costs and retained raw arrays; native diagnostic qualification remains separate. |
| Run calibration and design studies | [SBC](sbc-runner.md), [reading rules](calibration-readings.md), [design studies](design-studies.md); current/minimum study jobs execute existing source examples and fixtures. Their small illustrative banks do not certify application calibration or power. |
| Use native libraries | [Capabilities](capabilities.md) names required optional jobs and their actual examples. Imports are required by qualification recipes; a core test's optional skip is not native qualification. Provider tests retain their separate GPL distribution and framework scope. |

`just docs` and `just ci` check source inventory equality and rendered public
object/method anchors. They reject stale geometry, raw-importance and paired precision/cost field descriptions and
rendered private lifecycle members. Core tests execute the actual information
guide and shared-constant reference block. Negative controls change source
exports, fields and methods and supply missing/stale/private rendered fixtures.
No shared typing object is mutated to manufacture documentation.

This is an inventory and a growing set of enforced record contracts. The broader
[field and example audit in #127](https://github.com/ACCIDDA/op_infer/issues/127)
remains open: remaining core records, provider field/lifecycle documentation,
all actual tutorial sources and optional-extra mappings still need semantic
review. A path mapping or rendered anchor alone does not establish that every
operation is illustrated correctly. Scientific thresholds, numerical
qualification, inference adequacy and application-specific uncertainty rules
remain separate from documentation completeness.
