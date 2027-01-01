"""Check the within-host example against independent solvers and densities."""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy import integrate, special, stats

from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]
for name in ("jax", "numpyro", "op_system", "op_engine", "sbi", "trade_study"):
    pytest.importorskip(name)
jax = importlib.import_module("jax")


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Import the example as a script would, in float64."""
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = importlib.import_module("jax.experimental").enable_x64
    with enable_x64():
        yield importlib.import_module("within_host_workflow")


def _sites(example: Any, count: int) -> dict[str, np.ndarray[Any, Any]]:  # noqa: ANN401
    key = RandomKey(seed=11, stream="test/sites")
    return dict(example.PRIOR.sample(key, sample_shape=(count,)))


def _reference_load(
    example: Any,  # noqa: ANN401
    sites: dict[str, float],
) -> np.ndarray[Any, Any]:
    """Solve natural-scale equations with SciPy, host by host."""
    exposure = -2.0 * special.expit(sites["exposure"])
    grid = np.full((4, 6), np.nan)
    for host, days in enumerate(example.DAYS.values()):
        growth = math.exp(
            sites["growth_location"]
            + math.exp(sites["growth_log_scale"]) * sites[f"growth_z_{host}"]
        )

        def rhs(_t: float, y: Any, growth: float = growth) -> list[float]:  # noqa: ANN401
            return [-y[0] * y[1], growth * y[0] * y[1] - 3.0 * y[1]]

        solution = integrate.solve_ivp(
            rhs,
            (exposure, days[-1]),
            [1.0, 1e-6],
            t_eval=days,
            method="LSODA",
            rtol=1e-10,
            atol=1e-16,
        )
        grid[host, : len(days)] = np.log(solution.y[1])
    return grid


def test_solve_and_score_match_scipy(example: Any) -> None:  # noqa: ANN401
    """The compiled solve, readout and censoring agree with direct formulas."""
    problem = example.build()
    batch = _sites(example, 6)
    reports = problem.simulate(batch, RandomKey(seed=11, stream="test/noise"))
    mask = problem.cohort.masks[example.CHANNEL]
    assert reports.shape == (6, 2, 4, 6)
    assert np.isnan(reports[:, :, ~mask]).all()
    assert set(np.unique(reports[:, 1][:, mask])) == {-1.0, 0.0}
    for index in range(6):
        sites = {name: float(value[index]) for name, value in batch.items()}
        load = np.asarray(
            problem.log_load({k: jax.numpy.asarray(v) for k, v in sites.items()})
        )
        expected = _reference_load(example, sites)
        np.testing.assert_allclose(load[mask], expected[mask], atol=2e-3)
        mean = 7.0 + load[mask] / math.log(10)
        value, status = reports[index][:, mask]
        terms = np.where(
            status == 0,
            stats.norm.logpdf(value, mean, 0.3),
            stats.norm.logcdf(3.0, mean, 0.3),
        )
        score = problem.log_likelihood(
            {k: jax.numpy.asarray(v) for k, v in sites.items()},
            jax.numpy.asarray(reports[index]),
        )
        np.testing.assert_allclose(float(score), terms.sum(), rtol=1e-10)


def test_gradient_is_finite_and_matches_differences(example: Any) -> None:  # noqa: ANN401
    """Masked cells stay out of the gradient; every site contributes."""
    problem = example.build()
    batch = _sites(example, 1)
    reports = jax.numpy.asarray(
        problem.simulate(batch, RandomKey(seed=12, stream="test/noise"))[0]
    )
    sites = {name: jax.numpy.asarray(value[0]) for name, value in batch.items()}
    score = jax.jit(lambda s: problem.log_likelihood(s, reports))
    slope = jax.grad(score)(sites)
    for name, value in sites.items():
        step = 1e-5
        above, below = (score({**sites, name: value + d}) for d in (step, -step))
        difference = float(above - below) / (2 * step)
        assert float(slope[name]) != 0
        np.testing.assert_allclose(float(slope[name]), difference, rtol=1e-4, atol=1e-5)


def test_features_mark_missing_and_censored_cells(example: Any) -> None:  # noqa: ANN401
    """Each cell carries presence, time, value and status; absent cells are zero."""
    problem = example.build()
    reports = problem.simulate(
        _sites(example, 3), RandomKey(seed=13, stream="test/noise")
    )
    cells = problem.features(reports).reshape(3, 4, 6, 4)
    mask = problem.cohort.masks[example.CHANNEL]
    assert cells.dtype == np.float32
    np.testing.assert_array_equal(cells[..., 0], np.broadcast_to(mask, (3, 4, 6)))
    assert not cells[:, ~mask].any()
    np.testing.assert_array_equal(
        cells[:, mask][..., 2:], np.moveaxis(reports, 1, -1)[:, mask].astype(np.float32)
    )


def _run(arguments: list[str], directory: Path) -> str:
    """Use a fresh process because the guide sets JAX's global precision."""
    return subprocess.run(  # noqa: S603 -- this interpreter and repository files
        [sys.executable, *arguments],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": str(ROOT / "examples")},
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_guide_block_runs(tmp_path: Path) -> None:
    """Run the literal short version printed on the guide page."""
    page = (ROOT / "docs/within-host-workflow.md").read_text()
    (block,) = re.findall(r"```python\n(.*?)```", page, re.DOTALL)
    check = "\nassert np.isfinite(score) and all(map(np.isfinite, slope.values()))\n"
    assert "(64, 4, 6)" in _run(["-c", block + check], tmp_path)


def test_small_workflow_keeps_every_record(tmp_path: Path) -> None:
    """Exercise both estimators and both SBC banks at the smallest useful size."""
    directory = tmp_path / "out"
    _run(
        [
            str(ROOT / "examples/within_host_workflow.py"),
            str(directory),
            "--simulations=200",
            "--epochs=2",
            "--npe-replicates=3",
            "--nuts-replicates=1",
        ],
        tmp_path,
    )
    report = json.loads((directory / "report.json").read_text())
    assert report["npe_sbc"]["requested"] == 3
    assert report["npe_sbc"]["failed"] == 0
    assert report["nuts_sbc"]["requested"] == 1
    assert len(list((directory / "npe-sbc").glob("rep_*.json"))) == 3
    assert len(list((directory / "nuts-sbc").glob("rep_*.json"))) == 1
    assert report["npe_sbc"]["gate"]["underpowered"]
    with np.load(directory / "fits.npz") as fits:
        assert fits["npe_exposure"].shape == (1000,)
        assert fits["nuts_exposure"].shape == (1000,)
        # The prior SDs are 1 and 0.2, so an ignored likelihood would fail here.
        assert fits["nuts_exposure"].std() < 0.7
        assert fits["nuts_growth_location"].std() < 0.15
    assert report["nuts_diagnostics"]["adequate"]
    assert report["nuts_sbc"]["failed"] == 0


def test_npe_learns_the_parameters_of_its_own_names(
    example: Any,  # noqa: ANN401
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each training column holds the parameter that produced the same row of data."""
    seen: dict[str, Any] = {}

    def record(theta: Any, observations: Any, **options: Any) -> object:  # noqa: ANN401
        seen.update(options, theta=theta.numpy(), observations=observations.numpy())
        return object()

    monkeypatch.setattr(example, "fit_npe", record)
    monkeypatch.setattr(example, "NpeEnsemble", lambda members: members)
    problem = example.build()
    key = RandomKey(seed=14, stream="test/npe")
    example.train_npe(problem, key, simulations=2000, epochs=1)
    names = seen["settings"].parameter_names
    assert names == example.POPULATION.parameter_names
    prior = {p.name: p.distribution for p in example.PRIOR.parameters}
    for column, name in enumerate(names):
        law = prior[name]
        values = (seen["theta"][:, column] - law.loc) / law.scale
        assert stats.kstest(values, "norm").pvalue > 1e-3
    # A later exposure delays the first rise, and faster growth raises the load.
    load = seen["observations"].reshape(2000, 4, 6, 4)[:, :, 0, 2].mean(axis=1)
    for name in ("growth_location", "exposure"):
        column = names.index(name)
        assert np.corrcoef(seen["theta"][:, column], load)[0, 1] > 0.3
