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

The [record field tables](api-records/mixtures.md) supplement source Attributes
for every remaining core record and the [separate GPL provider](provider.md).
The [operation contracts](api-operations.md) clarify native inputs, return values,
callback responsibilities and failure behavior where concise source docstrings
need more context. Record layouts, parameter signatures and actual rendered
table cells are checked against their manifests; all other core record fields
must have explicit source Attributes. Runtime source is unchanged by these
supplements, preserving existing source-bound numerical illustration receipts.

`just docs` and `just ci` reject changed exports/owned methods, stale source
Attributes or supplemental table text, and private lifecycle anchors. Tests
exercise missing export/field/method, missing/stale/private rendered fixtures and
missing/changed supplemental tables. The actual information guide, shared
constants, complete core/study guide blocks and provider dry-run execute from
their published sources with known-answer or invariant checks.

`scripts/tutorial_inventory.json` classifies every Python fence by its exact
source digest. Self-contained blocks execute in page order; the study and native
RNG blocks run in the corresponding required optional jobs. Contextual fragments
are labeled with their required project artifacts and mapped to complete tested
consumers. This mapping does not claim that a contextual fragment ran as a
standalone program. The CUDA recipe retains a separate device requirement;
CPU execution is not CUDA qualification. Included retained output files remain
checked by their existing illustration-producer tests.

The documentation audit does not establish new numerical qualification,
inference adequacy, application calibration or a performance improvement.
Scientific thresholds and application-specific uncertainty rules remain the
consumer's responsibility. Publication and version promotion use the separate
release workflow after review and validation.
