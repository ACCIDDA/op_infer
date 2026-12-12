# FlepiMoP process provider

This separate GPL distribution keeps framework imports out of the MIT core. Install `flepimop2-op-infer` with its exact core pin. Project factories own scientific callbacks and any system/engine bindings. The provider implements configuration and artifact plumbing, not another sampler.

`InferProcess` owns no public lifecycle override: the framework supplies registration, construction and `execute()`. The private `_process` hook delegates SBC/design and calibration reporting. Generated Pydantic and inherited framework utilities are upstream APIs, not additional provider record fields. Frozen `SBCWorkflow` fields do not freeze callback closures or array buffers.

## Plan without importing project code

This complete block uses the real framework discovery API. The deliberately unavailable factory verifies that dry-run does not import or invoke scientific callbacks.

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from flepimop2.process.abc import build
from flepimop2.process.op_infer import InferProcess

with TemporaryDirectory() as scratch:
    directory = Path(scratch) / "ranks"
    process = build(
        {
            "module": "op_infer",
            "operation": "sbc",
            "directory": directory,
            "replicate_ids": [0, 1, 2],
            "seed": 39,
            "factory": "unavailable_project:workflow",
        }
    )
    assert isinstance(process, InferProcess)
    process.execute(dry_run=True)
    assert not directory.exists()
```

Actual SBC execution/resume, design scoring, calibration reporting, missing-bank refusal and mode validation run in `flepimop2-op_infer/tests/test_provider_scaffold.py` against installed core/provider wheels. Its analytic Normal callbacks retain underpowered labels; three demonstration trials are not calibration evidence. The provider qualification runs separately against the published framework floor and the pinned newer framework; those compatibility claims are distinct.

## SBCWorkflow

`flepimop2.process.op_infer.SBCWorkflow`

| Field | Contract |
| --- | --- |
| `estimands` | Named scalar SBCEstimand callbacks and prior-SD/atom declarations. |
| `estimator` | Callback returning SBCFit from simulated data and its addressed fitting key. |
| `mask` | Optional true-is-observed mask aligned with observed data; absent delegates to run_sbc, which derives the mask from finite observed cells. |
| `observed` | Caller-owned observed-data array defining the SBC data layout. |
| `prior_sampler` | Callback drawing one named parameter mapping from its addressed RandomKey. |
| `provenance` | Exact scientific and execution declarations for this workflow; factory owns system/engine bindings. |
| `simulator` | Callback generating measurements from the supplied parameters on the separate simulation key. |

::: flepimop2.process.op_infer.SBCWorkflow
    options:
      inherited_members: false
      members: false

## InferProcess

`flepimop2.process.op_infer.InferProcess`

| Field | Contract |
| --- | --- |
| `alpha` | Calibration testing level strictly between zero and one. |
| `bins` | Histogram bin count for calibration aggregation, at least two. |
| `directory` | Replicate-artifact directory with immutable core resume contract. |
| `factory` | Importable module:callable returning SBCWorkflow or DesignStudy; required for sbc/design and forbidden for calibrate. Dry-run never imports it. |
| `max_failed_fraction` | Allowed failed-attempt fraction in [0,1] for the complete planned bank. |
| `max_flagged` | Nonnegative allowed flagged-quantity count for the calibration gate. |
| `must_pass` | Named quantities required to pass the calibration gate. |
| `n_jobs` | Worker count delegated to the core study runner; not a native sampling-thread control. |
| `operation` | sbc, design or calibrate; selects core runner delegation or complete-bank reporting. |
| `parameters` | Keyword arguments passed to the project factory; caller owns JSON/configuration and callback semantics. |
| `power_floor` | Positive usable-replicate power floor for report labeling; default 1000, independent of replicate_ids length. |
| `provenance` | Expected complete-bank provenance required for calibrate; workflow factories supply their own provenance for sbc/design. |
| `replicate_ids` | Nonempty distinct planned replicate addresses, validated through RandomKey. |
| `report` | Required calibrate output path whose immediate parent differs from the replicate directory; nested subdirectories are permitted by this check. Otherwise optional. |
| `seed` | Nonnegative addressed seed below 2**128. |

::: flepimop2.process.op_infer.InferProcess
    options:
      inherited_members: false
      members: false
