# Reuse a trained map and retain the decision gate

The [exact-map companion](design-studies.md#reusing-an-amortized-estimator) demonstrates
conditioning with a closed-form posterior. It does not train a network.
`examples/trained_npe_design.py` adds a genuinely trained native sbi companion,
using the existing Gaussian reference recipe and checkpoint/snapshot boundary.
It introduces no new architecture, encoder or sampler.

The training bank has 4,096 independent rows. Each row has two full-real Normal
latent parameters and up to three scalar Normal measurements. The fixed recipe
trains for 121 epochs, saves the checkpoint and weights, checks nine conditional
moment cases, and retains all 32 SBC attempts. Those SBC attempts are deliberately
underpowered. Conditional moment agreement does not establish calibration over
the observation domain.

## Reuse within the declared layout

The two candidate models differ by a known mean shift. Subtracting that shift
before conditioning maps their two independent Normal latent parameters to the
same trained prior; the translation has unit Jacobian. Add it back when scoring
held-out measurements. This is a declared coordinate reuse, not permission to
apply one network to an arbitrary changed prior or observation law.

A study cohort contains four independent latent units. Each unit supplies either
one or three fitting measurements and one held-out measurement. The network sees
a `(3,1)` condition per unit: present measurement rows are finite, and absent rows
are entirely NaN. It never receives the held-out column. This uses the trained
whole-row mask and size scope; it does not support arbitrary partially missing
feature vectors or longitudinal encoders.

One retained network conditions every unit. The estimator identity binds the
actual weights, original training-bank/provenance records, source, feature layout,
design sizes and mean translations. Training, diagnostic generation, posterior
sampling and gated evaluation have separately addressed streams. Reusing an
estimator does not make its training bank independent of itself; the evaluation
and diagnostic banks are independently generated from that training bank.

## Read two different outputs

The actual `DesignStudy` keeps all design gates closed because no powered
calibration admission was supplied. It retains every planned trial as failed for
that reason and emits no admitted model/design verdict. The example also saves
a separate raw-conditioning panel, which exercises the trained map on independent
cohorts. Its scores are diagnostic artifacts, not accepted comparison results.

The raw panel writes its complete planned ledger before callbacks. Each
conditioning input and successful unit draw bank is retained. Declared native
sampling refusals and nonfinite scores remain failed diagnostic rows. Unexpected
programming faults retain a fault record and propagate. A later success never
erases an earlier failure. To admit a real comparison, qualify the estimator and
target with an independently justified calibration plan; do not change the gate
to make this small illustration produce a preferred answer.

## Execute on CPU

From development source containing this example, use the explicitly tested CPU
installation. The CPU Torch wheel is optional and does not change core package
dependencies:

```sh
uv sync --dev --extra study --extra diagnostics
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip install 'sbi==0.28.0'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout 3600 uv run --no-sync python examples/trained_npe_design.py NEW
```

Use a new output directory. Retain the exact public source commit and dependency
freeze. Checkpoints/snapshots have their documented exact-runtime restrictions;
this recipe does not qualify cross-version resume. Training progress and the
native checkpoint remain available during execution; the one-hour supervisor
bounds the optional workload. This belongs to optional native qualification,
not the fast core-only documentation checks.

The summary separates training/reference, loading/setup, gated-study execution
and raw-conditioning reuse costs, and records elapsed campaign cost. Startup and
imports before `main`, and the final summary write, are excluded. Experimental
cost is eight or sixteen measurements per cohort, including the four held-out
measurements common to both designs; compute seconds remain a separate quantity. The reference training and all qualification artifacts are
paid once when describing reuse, including failed or underpowered evidence.

Continue to [native NPE](sbi-npe.md), [design-study contracts](design-studies.md),
[calibration planning](coverage-planning.md) and
[the model-to-decision control](https://github.com/jcm-sci/trade-study/blob/main/examples/model_to_decision.py).
The last example uses an exact Gaussian estimator; it is a distinct analytic
control, not an alternative account of this trained network's qualification.
