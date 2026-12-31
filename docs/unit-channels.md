# Several observation channels per unit

`op_infer.cohort` aligns measurement tables to an explicit unit order. Each channel
has its own maximum number of measurements. Missing cells have a false mask;
a unit with no measurements remains in the layout. Repeated times are retained.

```python
import numpy as np
from op_infer.cohort import ChannelLayout, ChannelRecords, CohortLayout

layout = CohortLayout(
    units=("a", "b", "c"),
    channels=(ChannelLayout(name="load", size=2), ChannelLayout(name="wells", size=1)),
)
cohort = layout.align(
    {
        "load": ChannelRecords(("b", "a", "a"), [2.0, 3.0, 1.0], [4.0, 2.0, 5.0]),
        "wells": ChannelRecords(("a",), [4.0], [7]),
    }
)
assert cohort.values["load"][0].tolist() == [5.0, 2.0]
assert cohort.masks["wells"].tolist() == [[True], [False], [False]]
assert cohort.records()["load"].units == ("a", "a", "b")
grid = cohort.time_grid()
assert grid.times.shape == (3, 3)
solution = np.exp(-np.array(grid.times))
assert grid.select("load", solution).shape == (3, 2)
features = cohort.features()
assert features.shape == (3, 9)
assert np.isnan(features[2]).all()
```

The merged grid has one row per unit and a fixed width equal to the sum of the
channel sizes. Padded times repeat the unit's last measurement time across all
channels; a unit with no measurements uses zero. These times are finite and
nondecreasing. A caller can solve each unit on its grid row, including through a
dynamic fixed forward, and select each channel from the resulting
`(..., units, times)` array. `select` preserves NumPy, JAX or Torch arrays and
leading batch axes. The layout does not implement an ODE solver or interpolation.

`cohort.scoring_arguments(namespace)` returns `observed`, `masks` and `cell_data`
for `StatisticalModel.log_prob`. Columns such as censoring status and limits follow
the same sorting and padding as the measurements. The observation law validates
their interpretation. Its existing requirement that masks and cell data match the
latent shape still applies when scoring parameter batches.

`features` encodes each cell as a presence flag, time, value and selected cell-data
columns. Missing cells become zeros and units with no measurements become NaN
rows, as expected by the masked NPE adapter. Select columns explicitly when an
unused infinite censoring limit would otherwise enter the network. Encoded
observed values must be finite. For simulated values, supply their own cell data;
observed censoring status is never reused implicitly. Feature scaling remains the
caller's choice.

Records, cohorts and grids copy their arrays and expose read-only buffers and
mappings. The layout reference identifies units, channel order and padded sizes;
the cohort reference also identifies times, values, masks and cell-data columns.

Times and aligned measurement values use float64. Conversion must preserve each
numeric value exactly; an integer such as `2**53 + 1`, or a wider floating value
that would round, is refused. Large exactly representable integers remain valid.
Cell-data columns retain their input numeric dtype during storage and round trips.
Selected observed feature columns must also convert to float64 without rounding;
exclude an unused identifier column when encoding it would lose precision.
Native backend conversions and the NPE example's explicit float32 training choice
retain their own precision requirements.

## The same cohort in native NUTS and masked NPE

`examples/unit_channels.py` composes one `StatisticalModel` with two families:
Normal log viral loads clipped at a detection limit and binomial positive antibody
wells. Both channels use the same two unknown parameters. This is a small invented
analytic model, not a fitted biological analysis or a hierarchical ODE.

```shell
python examples/unit_channels.py nuts
python examples/unit_channels.py npe
```

The first command needs the `numpyro` extra and the second the `sbi` extra. Both
print posterior means and standard deviations beside a separate SciPy grid
calculation over the original measurement rows. The grid is a finite numerical
approximation; its moments are checked under refinement. The NPE example uses
fixed missingness and finite training; reaching its epoch limit can produce a
native convergence warning. Moment agreement on this one dataset is an execution
check, not posterior calibration or an adequacy decision for new data. The NPE
example explicitly uses float32 training inputs and prior coordinates, following
the native adapter contract; this precision choice is part of its source reference.

`just qualify-cohort` requires NumPy, JAX, Torch, NumPyro and sbi, and refuses
skipped cases. It checks ragged round trips, row likelihoods, native channel
selection, encoding, reference identities and both fits. CUDA, arbitrary ragged
solver batches and a changing missingness design are outside these checks.
